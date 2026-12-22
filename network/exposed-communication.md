# Exposed Communication by Parallelism Pattern

In this chapter we explore the impact of performing concurrent communications and computation for various parallelism patterns. [comm-compute-overlap-bench.py](benchmarks/README.md#comm-compute-overlap-bench) was used to perform the measurements. This benchmark was run for multiple data and model parallelism patterns on one and four nodes, thus exercising both intra- and inter-node use cases.

All the numbers in this chapter were measured over NVLink within 1 8x B200 node, and over NVLink and [EFA](README.md#efa) across 4 of them, with 32 layers of Llama-3.1-8B and 8Ki tokens per GPU, unless it says otherwise. If you need to understand your particular use case on a specific cluster you use, I highly recommend that you perform your own measurements.

The benchmark ran a training step's collectives on their own CUDA streams next to the compute of a stack of transformer layers, and timed the whole step and each of its phases - forward, backward and after the optimizer step - 3 ways:

- **compute alone** - the step without its collectives
- **comm alone** - the collectives without the compute
- **overlapped** - both together, as in training

From these it reported what the communication cost the step, in 3 metrics:

- **exposed comm** - how much longer the overlapped step took than the compute alone: the communication that didn't overlap with the compute, as in [Comms and compute overlap](README.md#comms-and-compute-overlap), plus how much the two slowed each other down, so it can come out longer than the comm alone.
- **comm cost** - the exposed comm as a percentage of the comm alone: 0% when all of the communication overlapped, 100% when none of it did, and above 100% when the step took longer still, as when the ranks waited at each collective for the slowest one.
- **compute slowdown** - the exposed comm as a percentage of the compute alone: how much longer the step took because of its communication, not how much slower the compute kernels ran.

Compute and communication slow each other down because kernels running at the same time compete for the SMs, the GPU's streaming multiprocessors, and for the memory bandwidth.

The benchmark has a pattern for each parallelism it measures, which the tables below name in their pattern column. Refer to [the benchmark's documentation](benchmarks/README.md#comm-compute-overlap-bench) to learn how to run each pattern and change its settings.

## Data-parallel patterns

The data-parallel patterns:

- **`ddp`** - PyTorch's [DDP](../training/model-parallelism/README.md#ddp) ([paper](https://arxiv.org/abs/2006.15704)): backward all-reduces the gradients in buckets of whole parameters, each as soon as it reaches the size in MiB that the `bucket_cap_mb` argument sets, while it goes on computing the gradients of the earlier layers.
- **`fsdp`** - PyTorch's [FSDP2](../training/model-parallelism/README.md#zero-data-parallelism) ([paper](https://arxiv.org/abs/2304.11277)), with `fully_shard()` on each transformer layer: each layer's parameters are all-gathered a layer ahead of its compute, in forward and again in backward unless `reshard_after_forward` is `False`, and backward reduce-scatters each layer's gradients. With `reshard_after_forward=False`, `reshard_after_forward=0` in the benchmark, each layer keeps its gathered parameters from its forward until its backward, as FSDP1's `ShardingStrategy.SHARD_GRAD_OP` does. The tables call this setting `fsdp` (ZeRO-2 mode), a name for its memory: unlike `ds-zero2` it all-gathers in forward, not after the optimizer step. The reduce-scatters share the all-gathers' NCCL communicator, which runs its collectives one at a time, unless `separate_rs_group=1` gives them one of their own, as FSDP2's `set_separate_reduce_scatter_group()` method does.
- **`ds-zero2`** - DeepSpeed's [ZeRO-2](../training/model-parallelism/README.md#zero-data-parallelism) ([paper](https://arxiv.org/abs/1910.02054)): backward all-reduces the gradients in buckets of as many elements as the `reduce_bucket_size` config key sets, and after the optimizer step the updated parameters are all-gathered in one call. With the `overlap_comm` config key at its default, `overlap_comm=0`, the all-reduces run on the compute stream, so backward waits for each, and with `overlap_comm=1` they run on a stream of their own while backward goes on. With `overlap_comm=1` ZeRO-1 makes the same collectives, and `ds-zero1` exposed 2.6ms more than `ds-zero2` over 1 node with 32Ki tokens per GPU and 9ms less with 64Ki, so the tables show only `ds-zero2`.
- **`ds-zero3`** - DeepSpeed's [ZeRO-3](../training/model-parallelism/README.md#zero-data-parallelism) ([paper](https://arxiv.org/abs/1910.02054)): each linear layer's weight is all-gathered when its module needs it, with a prefetch of the next weights of up to as many elements as the `stage3_prefetch_bucket_size` config key sets, and backward reduce-scatters the gradients in buckets of `reduce_bucket_size` elements on a stream of its own.

The next 2 sections give every pattern's measurements over 1 node and over 4, and the 4 after them explain what drove each pattern's numbers: [DDP's](#ddps-exposed-communication), [FSDP2's](#fsdp2s-exposed-communication), [DeepSpeed ZeRO-2's](#deepspeed-zero-2s-exposed-communication) and [DeepSpeed ZeRO-3's](#deepspeed-zero-3s-exposed-communication) exposed communication.

### Data-parallel patterns measured on a single node

Here is each pattern on one 8x B300 node, with full activation checkpointing and the defaults of its framework unless the row names a setting, with 32Ki tokens per GPU in one sequence, sorted by compute slowdown, ascending. Each row is the one of 5 runs with the median exposed comm over the step. The compute alone took about 2.7s:

| pattern                               | compute<br>slowdown | comm<br>alone<br>ms | exposed<br>comm<br>ms | comm<br>cost |
| :------------------------------------ | ------------------: | ------------------: | --------------------: | -----------: |
| `fsdp` (ZeRO-2 mode)                  |                0.8% |             46.85ms |               22.00ms |          47% |
| `fsdp`                                |                1.0% |             66.26ms |               28.31ms |          43% |
| `fsdp` with `separate_rs_group=1`     |                1.3% |             64.38ms |               34.61ms |          54% |
| `ds-zero2` with `overlap_comm=1`      |                1.3% |             54.38ms |               36.41ms |          67% |
| `ddp`                                 |                1.9% |             53.68ms |               53.41ms |         100% |
| `ds-zero2`                            |                2.1% |             57.48ms |               56.71ms |          99% |
| `ds-zero3`                            |                2.2% |             71.02ms |               57.69ms |          81% |

`ddp` communicates only in backward. The FSDP2 rows and ZeRO-3 all-gather the parameters in forward as well, and all but `fsdp` (ZeRO-2 mode) all-gather them again in backward. `ds-zero2` all-gathers them after the optimizer step, where no compute overlaps with it.

Here is each pattern's step split into phases, in the order of the table above, leaving out the phases that communicate nothing. Each phase is timed by its slowest rank, not always the same one, so the phases add up to more than the step:

| pattern                               | phase                    | comm<br>alone<br>ms | exposed<br>comm<br>ms | comm<br>cost |
| :------------------------------------ | :----------------------- | ------------------: | --------------------: | -----------: |
| `fsdp` (ZeRO-2 mode)                  | forward                  |             21.91ms |               13.35ms |          61% |
| `fsdp` (ZeRO-2 mode)                  | backward                 |             24.98ms |               23.28ms |          93% |
| `fsdp`                                | forward                  |             22.09ms |               13.14ms |          60% |
| `fsdp`                                | backward                 |             44.27ms |               28.21ms |          64% |
| `fsdp` with `separate_rs_group=1`     | forward                  |             22.00ms |               13.80ms |          63% |
| `fsdp` with `separate_rs_group=1`     | backward                 |             42.49ms |               34.15ms |          80% |
| `ds-zero2` with `overlap_comm=1`      | backward                 |             36.03ms |               42.45ms |         118% |
| `ds-zero2` with `overlap_comm=1`      | after the optimizer step |             18.25ms |               23.06ms |         126% |
| `ddp`                                 | backward                 |             53.57ms |               72.24ms |         135% |
| `ds-zero2`                            | backward                 |             39.01ms |               60.57ms |         155% |
| `ds-zero2`                            | after the optimizer step |             18.38ms |               22.26ms |         121% |
| `ds-zero3`                            | forward                  |             24.37ms |               27.46ms |         113% |
| `ds-zero3`                            | backward                 |             46.76ms |               51.55ms |         110% |

And drawn by [comm-compute-overlap-plot.py](benchmarks/comm-compute-overlap-plot.py): each bar is forward's compute alone and the communication exposed in forward, then the same for backward, then the communication exposed after the optimizer step, with the step's time as the label at the end of the bar:

![comm-compute-overlap-bench data-parallel patterns with 32Ki tokens per GPU](benchmarks/images/comm-compute-overlap-dp-seqlen32768-8xb300.png)

The phases of `ddp` and the DeepSpeed rows, forward included, added up to 23ms to 27ms more than their steps, and those of the FSDP2 rows 13ms to 15ms more, which fits how FSDP2 [keeps the ranks closer together](#fsdp2s-exposed-communication).

Here are the same patterns with 64Ki tokens per GPU, sorted by compute slowdown, ascending:

| pattern                               | compute<br>slowdown | comm<br>alone<br>ms | exposed<br>comm<br>ms | comm<br>cost |
| :------------------------------------ | ------------------: | ------------------: | --------------------: | -----------: |
| `fsdp` (ZeRO-2 mode)                  |                0.2% |             48.17ms |               15.63ms |          32% |
| `fsdp` with `separate_rs_group=1`     |                0.4% |             63.39ms |               32.60ms |          51% |
| `fsdp`                                |                0.5% |             66.67ms |               34.83ms |          52% |
| `ds-zero2` with `overlap_comm=1`      |                0.5% |             54.30ms |               36.38ms |          67% |
| `ds-zero2`                            |                0.6% |             57.33ms |               46.66ms |          81% |
| `ddp`                                 |                1.6% |             53.63ms |              120.43ms |         225% |
| `ds-zero3`                            |                2.0% |             70.25ms |              147.46ms |         210% |

A row's 5 runs spread by 5ms to 21ms in exposed comm, except with 64Ki tokens `ds-zero3`'s by 69ms and `ddp`'s by 269ms, 2 of whose runs exposed over 300ms.

The collectives took about as long as with 32Ki tokens and the compute alone 2.8 times as long, about 7.4s, so most compute slowdowns fell to 0.2% to 0.6% and `ddp`'s to 1.6%, but `ds-zero3`'s only to 2.0%.

And split into phases:

| pattern                               | phase                    | comm<br>alone<br>ms | exposed<br>comm<br>ms | comm<br>cost |
| :------------------------------------ | :----------------------- | ------------------: | --------------------: | -----------: |
| `fsdp` (ZeRO-2 mode)                  | forward                  |             22.12ms |                8.49ms |          38% |
| `fsdp` (ZeRO-2 mode)                  | backward                 |             26.10ms |               21.44ms |          82% |
| `fsdp` with `separate_rs_group=1`     | forward                  |             22.04ms |               12.18ms |          55% |
| `fsdp` with `separate_rs_group=1`     | backward                 |             41.38ms |               51.54ms |         125% |
| `fsdp`                                | forward                  |             22.33ms |               13.83ms |          62% |
| `fsdp`                                | backward                 |             44.31ms |               47.08ms |         106% |
| `ds-zero2` with `overlap_comm=1`      | backward                 |             35.99ms |               72.90ms |         203% |
| `ds-zero2` with `overlap_comm=1`      | after the optimizer step |             18.25ms |               23.64ms |         130% |
| `ds-zero2`                            | backward                 |             38.99ms |               92.18ms |         236% |
| `ds-zero2`                            | after the optimizer step |             18.23ms |               24.09ms |         132% |
| `ddp`                                 | backward                 |             53.53ms |              172.81ms |         323% |
| `ds-zero3`                            | forward                  |             24.36ms |               65.83ms |         270% |
| `ds-zero3`                            | backward                 |             45.16ms |              127.20ms |         282% |

And the corresponding plot:

![comm-compute-overlap-bench data-parallel patterns with 64Ki tokens per GPU](benchmarks/images/comm-compute-overlap-dp-seqlen65536-8xb300.png)

With the longer compute every row but `fsdp` (ZeRO-2 mode) exposed more in backward than with 32Ki tokens, and `ddp` and `ds-zero3` the most. Forward exposed about as much or less in the FSDP2 rows and [more in `ds-zero3`](#deepspeed-zero-3s-exposed-communication).

### Data-parallel patterns measured across nodes

The multi-node numbers were measured on 4 8x B300 nodes, 32 GPUs, with NVLink within each node and 16 400Gbps [EFA](README.md#efa) devices per node between them (`torch=2.14.0+cu130`, `nccl=2.30.7`). They are likely to be different with another number of nodes, another GPU or another network.

Here are the patterns over 4 nodes with 32Ki tokens per GPU, picked and sorted the same way. Their 1-node runs, with the same software, are the 32Ki-token table of [Data-parallel patterns measured on a single node](#data-parallel-patterns-measured-on-a-single-node):

| pattern                               | compute<br>slowdown | comm<br>alone<br>ms | exposed<br>comm<br>ms | comm<br>cost |
| :------------------------------------ | ------------------: | ------------------: | --------------------: | -----------: |
| `fsdp` (ZeRO-2 mode)                  |                1.2% |             68.59ms |               32.74ms |          48% |
| `ds-zero2` with `overlap_comm=1`      |                1.5% |             64.07ms |               40.15ms |          63% |
| `fsdp`                                |                1.5% |             92.46ms |               40.94ms |          44% |
| `fsdp` with `separate_rs_group=1`     |                1.5% |             83.80ms |               42.54ms |          51% |
| `ds-zero2`                            |                2.5% |             67.12ms |               67.99ms |         101% |
| `ds-zero3`                            |                2.8% |            102.23ms |               77.66ms |          76% |
| `ddp`                                 |                3.5% |            106.22ms |               97.44ms |          92% |

And split into phases:

| pattern                               | phase                    | comm<br>alone<br>ms | exposed<br>comm<br>ms | comm<br>cost |
| :------------------------------------ | :----------------------- | ------------------: | --------------------: | -----------: |
| `fsdp` (ZeRO-2 mode)                  | forward                  |             27.75ms |               20.03ms |          72% |
| `fsdp` (ZeRO-2 mode)                  | backward                 |             40.87ms |               32.22ms |          79% |
| `ds-zero2` with `overlap_comm=1`      | backward                 |             45.99ms |               64.31ms |         140% |
| `ds-zero2` with `overlap_comm=1`      | after the optimizer step |             18.07ms |               25.54ms |         141% |
| `fsdp`                                | forward                  |             27.67ms |               18.72ms |          68% |
| `fsdp`                                | backward                 |             64.87ms |               35.04ms |          54% |
| `fsdp` with `separate_rs_group=1`     | forward                  |             27.75ms |               18.73ms |          67% |
| `fsdp` with `separate_rs_group=1`     | backward                 |             56.08ms |               37.58ms |          67% |
| `ds-zero2`                            | backward                 |             49.01ms |               84.80ms |         173% |
| `ds-zero2`                            | after the optimizer step |             18.08ms |               24.12ms |         133% |
| `ds-zero3`                            | forward                  |             39.51ms |               34.27ms |          87% |
| `ds-zero3`                            | backward                 |             62.78ms |               70.66ms |         113% |
| `ddp`                                 | backward                 |            106.11ms |              141.64ms |         133% |

And the corresponding plot, with each pattern's 1-node step above its 4-node one:

![comm-compute-overlap-bench data-parallel patterns over 1 and 4 nodes with 32Ki tokens per GPU](benchmarks/images/comm-compute-overlap-dp-1-vs-4-nodes-seqlen32768-8xb300.png)

- The compute alone took about 2.5% longer than over 1 node; the benchmark reports the slowest of 32 GPUs instead of 8.
- The comm alone took 1.2 to 2.0 times as long as over 1 node, `ddp`'s the most.
- Every pattern exposed 8ms to 20ms more than over 1 node, except `ds-zero2` with `overlap_comm=1`, 4ms more, and `ddp`, 44ms more. `fsdp` (ZeRO-2 mode) still exposed the least, and `ddp` now the most.

And with 64Ki tokens per GPU, sorted the same way. The 1-node runs are the 64Ki-token table of [Data-parallel patterns measured on a single node](#data-parallel-patterns-measured-on-a-single-node):

| pattern                               | compute<br>slowdown | comm<br>alone<br>ms | exposed<br>comm<br>ms | comm<br>cost |
| :------------------------------------ | ------------------: | ------------------: | --------------------: | -----------: |
| `fsdp` (ZeRO-2 mode)                  |                0.3% |             67.51ms |               22.41ms |          33% |
| `fsdp` with `separate_rs_group=1`     |                0.5% |             84.29ms |               34.60ms |          41% |
| `ds-zero2` with `overlap_comm=1`      |                0.5% |             63.70ms |               36.18ms |          57% |
| `fsdp`                                |                0.6% |             92.90ms |               45.17ms |          49% |
| `ds-zero2`                            |                0.8% |             67.15ms |               60.75ms |          90% |
| `ds-zero3`                            |                3.3% |            101.31ms |              250.88ms |         248% |
| `ddp`                                 |                7.6% |            106.46ms |              573.98ms |         539% |

And split into phases:

| pattern                               | phase                    | comm<br>alone<br>ms | exposed<br>comm<br>ms | comm<br>cost |
| :------------------------------------ | :----------------------- | ------------------: | --------------------: | -----------: |
| `fsdp` (ZeRO-2 mode)                  | forward                  |             27.65ms |               10.67ms |          39% |
| `fsdp` (ZeRO-2 mode)                  | backward                 |             39.90ms |               48.04ms |         120% |
| `fsdp` with `separate_rs_group=1`     | forward                  |             27.82ms |               12.18ms |          44% |
| `fsdp` with `separate_rs_group=1`     | backward                 |             56.56ms |               61.36ms |         108% |
| `ds-zero2` with `overlap_comm=1`      | backward                 |             45.64ms |              125.45ms |         275% |
| `ds-zero2` with `overlap_comm=1`      | after the optimizer step |             18.05ms |               25.95ms |         144% |
| `fsdp`                                | forward                  |             27.86ms |               12.74ms |          46% |
| `fsdp`                                | backward                 |             65.13ms |               68.79ms |         106% |
| `ds-zero2`                            | backward                 |             49.03ms |              138.22ms |         282% |
| `ds-zero2`                            | after the optimizer step |             18.13ms |               26.25ms |         145% |
| `ds-zero3`                            | forward                  |             39.15ms |              149.73ms |         382% |
| `ds-zero3`                            | backward                 |             62.39ms |              171.31ms |         275% |
| `ddp`                                 | backward                 |            106.35ms |              683.59ms |         643% |

And the corresponding plot, with each pattern's 1-node step above its 4-node one:

![comm-compute-overlap-bench data-parallel patterns over 1 and 4 nodes with 64Ki tokens per GPU](benchmarks/images/comm-compute-overlap-dp-1-vs-4-nodes-seqlen65536-8xb300.png)

- The compute alone took about 2% longer than over 1 node.
- `ddp` and `ds-zero3` exposed 4.8 and 1.7 times as much as over 1 node, and every other pattern within 15ms of what it exposed over 1 node.
- As over 1 node, the phases of `ddp` and the DeepSpeed rows overshot their steps by more than those of the FSDP2 rows, 74ms to 114ms against 35ms to 38ms.
- A row's 5 runs spread by 5ms to 27ms in exposed comm over 4 nodes, except with 32Ki tokens `ddp`'s by 87ms.

### DDP's exposed communication

Now let's analyze each dp pattern.

`ddp` communicates only in backward. With 32Ki tokens per GPU it exposed no more than its comm alone, but with 64Ki 2.2 times its comm alone over 1 node and 5.4 times over 4.

DDP's bucket doesn't split a gradient: it closes once it reaches `bucket_cap_mb`, 25MiB by default, and Llama-3.1-8B's larger weights take 32MiB to 112MiB in bf16, so most weights get an all-reduce of their own: 5 per layer, 160 per step.

On 8x B300, traces with NVIDIA's [Nsight Systems](https://developer.nvidia.com/nsight-systems) (`nsys`) profiler, taken as in [NVIDIA Nsight Systems](../debug/pytorch.md#nvidia-nsight-systems), showed the compute next to the all-reduces running 8% to 15% longer than alone with both 32Ki and 64Ki tokens per GPU, but with 64Ki 2.4 times as much compute time ran next to them. The all-reduces take SMs from the compute, but limiting them to fewer thread blocks (CTAs) helped only with 32Ki tokens: with [`NCCL_MAX_CTAS`](README.md#nccl_min_ctas-and-nccl_max_ctas) at 8 instead of the 24 that NCCL picked, their comm alone took twice as long, and in 3 interleaved pairs of runs the step exposed 15ms to 21ms less with 32Ki tokens and 64ms to 81ms more with 64Ki.

Over 4 nodes with 64Ki tokens, the all-reduce kernels ran on each GPU for 4.7s to 5.6s per step, against 1.5s to 3.9s over 1 node, and the compute next to them ran 13% to 17% longer than alone. So the compute mostly ran slower rather than waited: its stream idled at most 0.11s longer than in the compute alone. Only in 1 of 5 traced steps were many all-reduces left when backward's compute ended, 63 to 65 of the 160, and the step waited 0.2s to 0.3s for them.

### FSDP2's exposed communication

`fsdp` (ZeRO-2 mode), which takes more memory, exposed the least per step with both token counts, over 1 node and over 4.

ZeRO-2 mode keeps the gathered parameters from forward to backward, 13GiB for 32 layers of Llama-3.1-8B, so backward only reduce-scatters, while the default `fsdp` all-gathers them again in backward.

FSDP2 copies each layer's gathered parameters out of the all-gather's buffer on the compute stream. In an `nsys` trace with 32Ki tokens per GPU that took 0.14ms per layer, 4.5ms over forward, about a third of the 13.14ms that `fsdp`'s forward exposed. The amount copied doesn't depend on the token count.

On a shared communicator an all-gather waits for the reduce-scatter before it, as section 3.3.2 of the [PyTorch FSDP paper](https://arxiv.org/abs/2304.11277) explains, and `separate_rs_group=1` removes that wait. It made no consistent difference: in the 4 step tables it exposed 11ms less to 6ms more than `fsdp`, within the spread of their runs. In an `nsys` trace over 1 node with 32Ki tokens the two collectives then ran at once, with 32 CTAs each, and the compute next to both ran 39% to 68% longer than alone, against 16% to 24% next to one.

FSDP2 keeps the ranks closer together than DDP and ZeRO do: each all-gather waits for its GPU's compute to copy out the previous layer's parameters, so on a faster GPU it starts earlier and holds its SMs longer while it waits for the other GPUs, which slows that GPU down.

### DeepSpeed ZeRO-2's exposed communication

I recommend you to turn `overlap_comm` on: with its default, `overlap_comm=0`, backward waits for each all-reduce, so ZeRO-2 exposed about all of its communication, and with 32Ki tokens per GPU `overlap_comm=1` cut that by 36% over 1 node and 41% over 4. ZeRO-1 with `overlap_comm=0` all-reduces the gradients only after backward, and over 1 node exposed 19% to 34% more than ZeRO-2.

Even with `overlap_comm=1`, ZeRO-2's all-gather of the updated parameters after the optimizer step doesn't overlap with compute at all, and with 32Ki tokens exposed about two thirds as much as the whole step. It also took longer in the step than in the comm alone, at a comm cost above 100%, though in an `nsys` trace over 1 node all 8 GPUs started it within about 0.03ms of each other. The trace doesn't show why.

Here is ZeRO-2's compute slowdown and comm alone over 1 node with `overlap_comm=1` and 32Ki tokens per GPU against its `reduce_bucket_size`, which counts elements and defaults to 5e8 (bolded row), sorted by `reduce_bucket_size`, ascending:

| `reduce_`<br>`bucket_size` | in bf16    | all-reduce<br>calls | compute<br>slowdown | comm<br>alone<br>ms |
| -------------------------: | ---------: | ------------------: | ------------------: | ------------------: |
|                     1.31e7 |      25MiB |                 192 |                2.2% |             69.76ms |
|                     1.25e8 |     238MiB |                  64 |                1.4% |             58.57ms |
|                      2.5e8 |     477MiB |                  32 |                1.7% |             55.50ms |
|                    **5e8** | **954MiB** |              **15** |            **1.3%** |         **54.38ms** |
|                        1e9 |    1907MiB |                   8 |                1.2% |             54.17ms |

And the same over 4 nodes:

| `reduce_`<br>`bucket_size` | in bf16    | all-reduce<br>calls | compute<br>slowdown | comm<br>alone<br>ms |
| -------------------------: | ---------: | ------------------: | ------------------: | ------------------: |
|                     1.31e7 |      25MiB |                 192 |                3.4% |            139.17ms |
|                     1.25e8 |     238MiB |                  64 |                1.9% |             88.43ms |
|                      2.5e8 |     477MiB |                  32 |                1.7% |             79.88ms |
|                    **5e8** | **954MiB** |              **15** |            **1.3%** |         **63.82ms** |
|                        1e9 |    1907MiB |                   8 |                1.3% |             58.25ms |

The smallest bucket, 25MiB in bf16 like DDP's default cap, cost the most, as it made 192 all-reduce calls against 15 at the default, each with a fixed cost. From a quarter of the default to twice it, the compute slowdown changed by under 1 percentage point. The [PyTorch DDP paper](https://arxiv.org/abs/2006.15704) describes the same trade-off: bigger buckets mean fewer calls, but a longer wait for the first bucket to fill.

### DeepSpeed ZeRO-3's exposed communication

With about as much communication alone as the default `fsdp`, ZeRO-3 exposed about twice as much with 32Ki tokens per GPU, in forward, in backward and over the step, and with 64Ki 4.2 times as much over the step on 1 node and 5.6 times on 4.

In backward ZeRO-3's all-gathers share a communicator with its gradient reduce-scatters, so an all-gather that the next layer needs can wait for a reduce-scatter to finish, and the compute waits for the all-gather. FSDP2's all-gathers queue the same way, but each starts a whole layer before its compute needs it, while ZeRO-3's default `stage3_prefetch_bucket_size` of 5e7 elements is less than one of Llama-3.1-8B's largest weights, so it prefetches about one weight ahead. In an `nsys` trace of one GPU over 4 nodes with 64Ki tokens, about 30% of the time that ZeRO-3's compute waited in backward for all-gathers went to those that had queued behind a reduce-scatter.

ZeRO-3's forward exposed 2.4 times as much with 64Ki tokens per GPU as with 32Ki over 1 node, and 4.4 times over 4 nodes. In an `nsys` trace over 1 B300 node with 64Ki tokens, about a third of what ZeRO-3 added to the compute stream's time over the whole step was extra idle time, and the rest compute kernels running longer. On B200, `nsys` traces over 1 node showed forward's all-gathers taking 27ms in the comm alone, but running for 59ms next to the compute with 8Ki tokens and 92ms with 16Ki: the longer they ran next to it, the more compute they slowed.

Here is ZeRO-3 over 4 nodes with 32Ki tokens per GPU, with its defaults (bolded row) and with the settings the benchmark tried instead: a larger `stage3_prefetch_bucket_size`, a smaller `reduce_bucket_size`, which defaults to 5e8, and the reduce-scatters and all-gathers on separate communicators, which DeepSpeed doesn't offer and the benchmark was patched for. Each row is the one of its 3 or 5 runs with the median exposed comm over the step, sorted by compute slowdown, ascending:

| `stage3_`<br>`prefetch_`<br>`bucket_size` | `reduce_`<br>`bucket_size` | reduce-<br>scatter<br>communicator | compute<br>slowdown | comm<br>alone<br>ms | exposed<br>comm<br>ms |
| ----------------------------------------: | -------------------------: | :--------------------------------- | ------------------: | ------------------: | --------------------: |
|                                       1e9 |                        5e8 | shared                             |                2.6% |             99.43ms |               71.41ms |
|                                       1e8 |                        5e8 | shared                             |                2.7% |            101.67ms |               74.77ms |
|                                     2.5e8 |                        5e8 | shared                             |                2.8% |            101.27ms |               76.90ms |
|                                   **5e7** |                    **5e8** | **shared**                         |            **2.8%** |        **102.23ms** |           **77.66ms** |
|                                       5e8 |                        5e8 | shared                             |                2.9% |            100.84ms |               79.43ms |
|                                       5e7 |                        1e8 | shared                             |                3.3% |            121.03ms |               92.05ms |
|                                     2.5e8 |                        1e8 | shared                             |                3.3% |            119.45ms |               92.20ms |
|                                     2.5e8 |                        5e8 | separate                           |                3.5% |             90.92ms |               97.32ms |
|                                       5e7 |                        5e8 | separate                           |                3.8% |             92.79ms |              104.29ms |
|                                     2.5e8 |                      2.5e7 | shared                             |                4.4% |            132.92ms |              120.24ms |
|                                       5e7 |                      2.5e7 | shared                             |                4.5% |            134.90ms |              124.17ms |

- With the shared communicator and the default reduce bucket, no larger prefetch bucket moved the median exposed communication outside the default's 5 runs, 68ms to 80ms. Smaller reduce buckets exposed more and lengthened the comm alone. None came near `fsdp`'s 40.94ms exposed.
- At the same bucket sizes a separate communicator for the reduce-scatters shortened the comm alone by about 10ms but exposed 20ms to 27ms more, and forward alone exposed 16ms to 17ms more, though no reduce-scatters run there. In an `nsys` trace of one GPU with a 2.5e8 prefetch bucket, before backward's first reduce-scatter, the compute idled about as long but ran about 35ms longer, next to all-gathers that took twice as long in total. For `fsdp` a separate communicator made [no consistent difference](#fsdp2s-exposed-communication).

### Data-parallel patterns with gradient accumulation

With gradient accumulation each optimizer step runs several micro-batches, each a forward and a backward, and sums their gradients. The benchmark's `gas` setting, named after DeepSpeed's `gradient_accumulation_steps` config key, sets the number of micro-batches. A pattern gains from more of them only as far as it skips its collectives in all but the last micro-batch:

- `ddp` all-reduces the gradients only in the last micro-batch's backward: DDP's [`no_sync()`](https://docs.pytorch.org/docs/stable/generated/torch.nn.parallel.DistributedDataParallel.html#torch.nn.parallel.DistributedDataParallel.no_sync) context manager skips it in the others.
- `ds-zero1` also reduces the gradients only in the last micro-batch, while `ds-zero2`, which keeps only its shard of the gradients, reduces them in every micro-batch, as [DeepSpeed's ZeRO-1 and ZeRO-2 code](https://github.com/deepspeedai/DeepSpeed/blob/master/deepspeed/runtime/zero/stage_1_and_2.py) does. Both all-gather the updated parameters once per step. As they differ here, the tables below show both, each with `overlap_comm=1`.
- `ds-zero3` and `fsdp` all-gather the parameters in every micro-batch's forward and backward, and reduce-scatter the gradients in every backward.
- FSDP2 can skip some of that in all the micro-batches but the last: [`set_requires_gradient_sync(False)`](https://docs.pytorch.org/docs/stable/distributed.fsdp.fully_shard.html#torch.distributed.fsdp.FSDPModule.set_requires_gradient_sync), `fsdp`'s `requires_gradient_sync=0`, accumulates the gradients unsharded instead of reduce-scattering them, and [`set_reshard_after_backward(False)`](https://docs.pytorch.org/docs/stable/distributed.fsdp.fully_shard.html#torch.distributed.fsdp.FSDPModule.set_reshard_after_backward), `reshard_after_backward=0`, keeps the parameters gathered after backward, so the next forward doesn't all-gather them again. Backward still does, unless FSDP2 runs in ZeRO-2 mode as well: then it all-gathers the parameters only once per step.

Here is each pattern's compute slowdown over 1 node with `gas=1` and `gas=8`, 32Ki tokens per GPU in each micro-batch, sorted by the compute slowdown with `gas=8`, ascending:

| pattern                                                                                | `gas=1` | `gas=8` |
| :------------------------------------------------------------------------------------- | ------: | ------: |
| `fsdp` (ZeRO-2 mode) with<br>`requires_gradient_sync=0`,<br>`reshard_after_backward=0` |    0.8% |    0.0% |
| `ds-zero1` with `overlap_comm=1`                                                       |    1.4% |    0.0% |
| `ddp`                                                                                  |    1.9% |    0.1% |
| `fsdp` with<br>`requires_gradient_sync=0`,<br>`reshard_after_backward=0`               |    1.0% |    0.3% |
| `ds-zero2` with `overlap_comm=1`                                                       |    1.3% |    0.6% |
| `fsdp`                                                                                 |    1.0% |    0.8% |
| `ds-zero3`                                                                             |    2.2% |    2.1% |

And over 4 nodes, sorted the same way. With `gas=1` the FSDP2 settings for accumulation change nothing, so the first `fsdp` row's `gas=1` cell comes from the `fsdp` (ZeRO-2 mode) row above, and the second's from `fsdp`:

| pattern                                                                                | `gas=1` | `gas=8` |
| :------------------------------------------------------------------------------------- | ------: | ------: |
| `fsdp` (ZeRO-2 mode) with<br>`requires_gradient_sync=0`,<br>`reshard_after_backward=0` |    1.2% |    0.0% |
| `ds-zero1` with `overlap_comm=1`                                                       |    1.4% |    0.1% |
| `fsdp` with<br>`requires_gradient_sync=0`,<br>`reshard_after_backward=0`               |    1.5% |    0.5% |
| `ds-zero2` with `overlap_comm=1`                                                       |    1.5% |    0.7% |
| `ddp`                                                                                  |    3.5% |    0.7% |
| `fsdp`                                                                                 |    1.5% |    1.2% |
| `ds-zero3`                                                                             |    2.8% |    2.3% |

The patterns that communicate once per step, `ddp`, `ds-zero1` and `fsdp` (ZeRO-2 mode) with both accumulation settings at 0, exposed no more with `gas=8` than with `gas=1`, except `ddp` over 4 nodes, which exposed 1.6 times as much, so with about 8 times the compute alone their compute slowdown fell to 0.7% or less. `fsdp` and `ds-zero3` communicate in every micro-batch, so their communication grew with the compute, and their compute slowdown hardly changed. `ds-zero2`, and `fsdp` with the 2 accumulation settings at 0 but not in ZeRO-2 mode, still repeat part of their communication in every micro-batch: `ds-zero2` its gradient all-reduces, and that `fsdp` row its all-gathers in backward.

So over 1 node gradient accumulation reverses how `ds-zero1` and `ds-zero2` compare with the default `fsdp`: with `gas=1` `fsdp` added less than both, and with `gas=8` more. FSDP2 in ZeRO-2 mode with both accumulation settings at 0 added the least either way, by trading memory for communication: the gradients accumulate unsharded, and the parameters stay gathered from the first forward to the last backward.

## Other parallelism patterns

The other parallelism patterns, each over groups of as many GPUs as its degree setting, which the tables below show in their degrees column, e.g. `tp=8`:

- **`tp`** - Megatron-LM's [tensor parallelism](../training/model-parallelism/README.md#tensor-parallelism) ([paper](https://arxiv.org/abs/1909.08053)): each layer's matmuls are split over the group, and their partial outputs are all-reduced in forward, while backward all-reduces each input gradient during the compute of the matching weight gradient.
- **`sp-megatron`** - Megatron-LM's [sequence parallelism](../training/model-parallelism/README.md#megatron-lms-sp) ([paper](https://arxiv.org/abs/2205.05198)), which runs only together with its tensor parallelism: `tp`, but each GPU runs the elementwise ops between the split matmuls, such as the residual adds, on its share of the tokens, so each all-reduce becomes an all-gather before the split matmuls and a reduce-scatter after them.
- **`sp-ulysses`** - DeepSpeed's [Ulysses](../training/model-parallelism/README.md#deepspeed-ulysses-sp) ([paper](https://arxiv.org/abs/2309.14509)): each GPU has a piece of one sequence, and all-to-alls before and after attention switch from splitting the sequence to splitting the attention heads, and back.
- **`cp-rsa`** - Transformer Engine's context parallelism with [ring self-attention](../training/model-parallelism/README.md#ring-attention-with-blockwise-transformers) ([paper](https://arxiv.org/abs/2105.13120), [blockwise version](https://arxiv.org/abs/2310.01889)): each GPU has a piece of one sequence, and computes attention to one GPU's keys and values while it sends them on to the next GPU in the ring. Each ring step's attention, forward and backward, is queued as one CUDA graph unless the `cuda_graphs` setting is 0.
- **`ep`** - Megatron-LM's Mixture-of-Experts [expert parallelism](../training/model-parallelism/README.md#expert-parallelism) ([paper](https://arxiv.org/abs/2006.16668)): all-to-alls send each token to the GPUs of its experts and back, and with `micro_batches=2` the all-to-alls of one micro-batch run during the compute of the other. A model's shared experts, if it has any, compute each GPU's own tokens before the router, or with `shared_expert_overlap=1` during the all-to-alls, as Megatron-LM's `--moe-shared-expert-overlap` runs them. With `dispatcher=deepep` it runs [DeepEP](https://github.com/deepseek-ai/DeepEP)'s dispatch and combine in their place - see [DeepEP measured on a single node](#deepep-measured-on-a-single-node). In both of its steps, the compute takes a stand-in for each all-to-all's output, as [How the step is measured](benchmarks/README.md#how-the-step-is-measured) explains.
- **`pp`** - Megatron-LM's interleaved 1F1B [pipeline parallelism](../training/model-parallelism/README.md#pipeline-parallelism) ([paper](https://arxiv.org/abs/2104.04473)): the layers are split into chunks of consecutive layers, 2 or more on each GPU, and each micro-batch goes through the chunks in order, each GPU sending a chunk's output to the GPU of the next chunk, and in backward the gradient of its input to the GPU of the previous one. A fourth trial runs the schedule with 1-element sends, which times the pipeline bubble: the time the GPUs wait for each other's compute.

The next section gives the measurements of `tp`, `sp-megatron`, `sp-ulysses` and `cp-rsa` over 1 node, and the 4 after it explain what drove each pattern's numbers, over 1 node and, where its groups can cross nodes, over 4, or 2 for pipeline parallelism: [tensor parallelism's](#tensor-parallelisms-exposed-communication), [sequence and context parallelism's](#sequence-and-context-parallelisms-exposed-communication), [expert parallelism's](#expert-parallelisms-exposed-communication) and [pipeline parallelism's](#pipeline-parallelisms-exposed-communication) exposed communication.

### Other parallelism patterns measured on a single node

Each pattern's groups spanned all 8 GPUs (`torch=2.14.0+cu130`, `nccl=2.30.7`).

Here is each pattern with each of its token counts, sorted by compute slowdown, ascending:

| pattern       | degrees | tokens | sequence<br>length | compute<br>slowdown | comm<br>alone<br>ms | exposed<br>comm<br>ms | comm<br>cost |
| :------------ | :------ | -----: | -----------------: | ------------------: | ------------------: | --------------------: | -----------: |
| `sp-ulysses`  | sp=8    |    8Ki |               64Ki |                3.2% |             23.76ms |               24.34ms |         102% |
| `cp-rsa`      | cp=8    |    8Ki |               64Ki |                4.8% |            281.45ms |               41.65ms |          15% |
| `sp-ulysses`  | sp=8    |    4Ki |               32Ki |                5.1% |             14.80ms |               14.02ms |          95% |
| `sp-ulysses`  | sp=8    |    2Ki |               16Ki |                9.5% |              9.35ms |               10.71ms |         115% |
| `cp-rsa`      | cp=8    |    4Ki |               32Ki |                9.7% |            145.93ms |               32.06ms |          22% |
| `cp-rsa`      | cp=8    |    2Ki |               16Ki |               21.5% |             77.68ms |               30.90ms |          40% |
| `tp`          | tp=8    |   32Ki |               32Ki |               22.6% |             91.64ms |               68.70ms |          75% |
| `tp`          | tp=8    |   16Ki |               16Ki |               29.5% |             50.53ms |               37.73ms |          75% |
| `sp-megatron` | tp=8    |   32Ki |               32Ki |               33.7% |            129.39ms |               93.89ms |          73% |
| `sp-megatron` | tp=8    |   16Ki |               16Ki |               46.4% |             66.93ms |               52.79ms |          79% |
| `tp`          | tp=8    |    8Ki |                8Ki |               50.9% |             35.51ms |               29.41ms |          83% |
| `sp-megatron` | tp=8    |    8Ki |                8Ki |               70.4% |             44.48ms |               35.98ms |          81% |

Notes:
- TP: tensor parallelism.
- SP: sequence parallelism - with `sp-megatron` Megatron-LM's, which splits the tokens between the split matmuls, and with `sp-ulysses` DeepSpeed Ulysses, which splits a sequence and attention heads over multiple GPUs.
- CP: context parallelism, which also splits one sequence over the GPUs, here with ring self-attention.
- tokens: per tensor-parallel group with `tp` and `sp-megatron`, and per GPU with the others, so the sequence length of `sp-ulysses` and `cp-rsa` is 8 times their tokens.

### Tensor parallelism's exposed communication

Tensor parallelism exposed about all of its forward communication and part of its backward communication, and Megatron-LM's sequence parallelism made the steps no faster.

In forward each all-reduce sums the output of the matmul just before it, and the next matmul needs the sum, so none of it can overlap with compute. In backward each input gradient is all-reduced, or reduce-scattered with sequence parallelism, while the weight gradient is computed. For that, Megatron-LM's [linear layers](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/tensor_parallel/layers.py) rely on the `CUDA_DEVICE_MAX_CONNECTIONS=1` environment variable to start those collectives before the matmuls they overlap with, and the `tp` and `sp-megatron` patterns set it unless it's set already: with it at 8, both exposed almost all of their backward communication, against about two thirds with 1.

Here are the `tp` and `sp-megatron` steps split into phases:

![comm-compute-overlap-bench tp and sp-megatron](benchmarks/images/comm-compute-overlap-tp-sp-megatron-8xb200.png)

`sp-megatron`'s compute alone was 8% to 11% shorter than `tp`'s, as the elementwise ops run on 1/8 of the tokens, but it communicates more, as its backward all-gathers the inputs of the column-parallel matmuls again for their weight gradients, and its steps took as long as `tp`'s, within 1.1ms.

`tp` and `sp-megatron` split the attention heads, and Llama-3.1-8B's 8 KV heads can't be split over more than 8 GPUs, so their groups stay within a node, where none of their communication crosses the network.

### Sequence and context parallelism's exposed communication

DeepSpeed Ulysses can't overlap any of its communication with compute, while ring attention overlaps more of it the longer the sequence, but computes attention slower, so over 1 node `sp-ulysses` took less time than `cp-rsa` for every sequence measured.

`sp-ulysses` exposed about all of its communication: each all-to-all needs the output of the compute before it, and the compute after it needs its output. Its comm cost went above 100% as the GPUs waited inside each all-to-all for the one whose compute before it finished last. Like `tp`, it splits the attention heads, so its groups stay within a node.

`cp-rsa` overlapped more of its communication the longer the sequence: doubling the sequence quadruples each ring step's attention compute, while the keys and values sent only double.

Here are the `sp-ulysses` and `cp-rsa` steps for the same sequences, split into phases:

![comm-compute-overlap-bench sp-ulysses and cp-rsa](benchmarks/images/comm-compute-overlap-sp-ulysses-cp-rsa-8xb200.png)

`cp-rsa` exposed less communication, but its steps took 15% to 41% longer than those of `sp-ulysses`, as the benchmark's ring attention computes each layer's attention in 8 smaller blocks, one per ring step, which ran at 781 to 878 TFLOPS, against about 1000 for the single attention call of `sp-ulysses`.

`cp-rsa` splits the sequence rather than the heads, so with `cp=32` its ring of 32 GPUs crosses the nodes. Here it is on 4 8x B200 nodes, with NVLink within each node and 8 400Gbps [EFA](README.md#efa) NICs per node between them (`torch=2.14.0+cu130`, `nccl=2.30.7`), with 32 layers of Llama-3.1-8B, against `cp=8` over 1 node, sorted by compute slowdown, ascending:

| pattern  | degrees | nodes | tokens | sequence<br>length | CUDA<br>graphs | compute<br>slowdown | comm<br>alone<br>ms | exposed<br>comm<br>ms | comm<br>cost |
| :------- | :------ | ----: | -----: | -----------------: | :------------- | ------------------: | ------------------: | --------------------: | -----------: |
| `cp-rsa` | cp=8    |     1 |    2Ki |               16Ki | yes            |               21.5% |             77.68ms |               30.90ms |          40% |
| `cp-rsa` | cp=32   |     4 |    4Ki |              128Ki | no             |               40.2% |           1063.88ms |              373.74ms |          35% |
| `cp-rsa` | cp=32   |     4 |    2Ki |               64Ki | yes            |              100.0% |            545.32ms |              325.32ms |          60% |

With `cp=32` each GPU's ring has 31 steps instead of 7, so its communication alone took 7 times as long, while its compute alone took only 2.3 times as long, from running its queries against 4 times as many keys. So 60% of the communication stayed exposed, against 40% within a node. With 8Ki tokens per GPU the step ran out of memory.

The 4Ki-token row ran without the CUDA graphs, which ran out of memory. Without them the host can't queue backward's kernels as fast as the GPU runs them, so the compute alone takes longer, and the same exposed communication makes a smaller compute slowdown: with 2Ki tokens per GPU it came out at 38.6% without the graphs, against 100% with them, for about the same exposed communication. So compare that row with the others by its exposed communication.

### Expert parallelism's exposed communication

Expert parallelism exposes about all of its communication unless the tokens are split into 2 micro-batches, and over 4 nodes even 2 micro-batches left 80% of it exposed. That is with NCCL's `all_to_all` calls: over 1 node, DeepEP's dispatch and combine made the same steps 8% to 13% faster, as [measured below](#deepep-measured-on-a-single-node).

Here is `ep` over 1 node, with 32 layers of Mixtral-8x7B and of Qwen3-30B-A3B, in sequences of half the tokens, so that one and two micro-batches (the mbs column) differ only in the micro-batches, sorted by compute slowdown, ascending. Mixtral-8x7B with 16Ki tokens didn't fit, as the benchmark keeps every collective output of the step in memory, to feed its [compute alone](benchmarks/README.md#comm-compute-overlap-bench):

| model         | degrees | tokens | sequence<br>length | mbs  | compute<br>slowdown | comm<br>alone<br>ms | exposed<br>comm<br>ms | comm<br>cost |
| :------------ | :------ | -----: | -----------------: | ---: | ------------------: | ------------------: | --------------------: | -----------: |
| Mixtral-8x7B  | ep=8    |    4Ki |                2Ki |    2 |                2.2% |             21.10ms |                7.39ms |          35% |
| Mixtral-8x7B  | ep=8    |    8Ki |                4Ki |    2 |                2.7% |             34.42ms |               18.24ms |          53% |
| Mixtral-8x7B  | ep=8    |    4Ki |                2Ki |    1 |                5.0% |             17.17ms |               16.03ms |          93% |
| Mixtral-8x7B  | ep=8    |    8Ki |                4Ki |    1 |                5.2% |             30.18ms |               34.02ms |         113% |
| Qwen3-30B-A3B | ep=8    |   16Ki |                8Ki |    2 |                9.9% |            112.37ms |               41.62ms |          37% |
| Qwen3-30B-A3B | ep=8    |    8Ki |                4Ki |    2 |               11.5% |             60.60ms |               21.85ms |          36% |
| Qwen3-30B-A3B | ep=8    |    4Ki |                2Ki |    2 |               13.7% |             34.41ms |               12.91ms |          38% |
| Qwen3-30B-A3B | ep=8    |   16Ki |                8Ki |    1 |               24.1% |            107.39ms |              100.65ms |          94% |
| Qwen3-30B-A3B | ep=8    |    8Ki |                4Ki |    1 |               28.7% |             56.08ms |               52.64ms |          94% |
| Qwen3-30B-A3B | ep=8    |    4Ki |                2Ki |    1 |               33.5% |             30.23ms |               29.45ms |          97% |

With one micro-batch `ep` exposed about all of its communication, as each dispatch all-to-all needs the router's output, and the experts need the dispatched tokens. With `micro_batches=2` it exposed about a third to a half of it.

Here are the Qwen3-30B-A3B steps with one and two micro-batches, split into phases:

![comm-compute-overlap-bench ep Qwen3-30B-A3B](benchmarks/images/comm-compute-overlap-ep-qwen3-30b-a3b-8xb200.png)

With 2 micro-batches each matmul computes half the tokens, which made the compute alone up to 7.5% longer, but the steps took 8.5% to 10.7% less time.

And the same for Mixtral-8x7B:

![comm-compute-overlap-bench ep Mixtral-8x7B](benchmarks/images/comm-compute-overlap-ep-mixtral-8x7b-8xb200.png)

Mixtral-8x7B's experts compute more per token sent, so it exposed little communication to begin with, and the 2% that 2 micro-batches added to its compute alone took back almost all the time they saved: the steps took less than 1% less time.

Here is Qwen3-30B-A3B on the same 4 8x B200 nodes with `ep=32`, so that its 128 experts are split 4 per GPU and the all-to-alls cross the nodes, with 4Ki and 8Ki tokens per GPU, sorted by compute slowdown, ascending:

| model         | degrees | tokens | sequence<br>length | mbs  | compute<br>slowdown | comm<br>alone<br>ms | exposed<br>comm<br>ms | comm<br>cost |
| :------------ | :------ | -----: | -----------------: | ---: | ------------------: | ------------------: | --------------------: | -----------: |
| Qwen3-30B-A3B | ep=32   |    8Ki |                4Ki |    2 |              254.8% |            609.29ms |              483.18ms |          79% |
| Qwen3-30B-A3B | ep=32   |    4Ki |                2Ki |    2 |              270.9% |            317.56ms |              254.21ms |          80% |
| Qwen3-30B-A3B | ep=32   |    8Ki |                4Ki |    1 |              313.8% |            582.77ms |              576.60ms |          99% |
| Qwen3-30B-A3B | ep=32   |    4Ki |                2Ki |    1 |              344.5% |            304.44ms |              303.35ms |         100% |

And with `ep=8` over 1 node, sorted the same way:

| model         | degrees | tokens | sequence<br>length | mbs  | compute<br>slowdown | comm<br>alone<br>ms | exposed<br>comm<br>ms | comm<br>cost |
| :------------ | :------ | -----: | -----------------: | ---: | ------------------: | ------------------: | --------------------: | -----------: |
| Qwen3-30B-A3B | ep=8    |    8Ki |                4Ki |    2 |               11.5% |             60.60ms |               21.85ms |          36% |
| Qwen3-30B-A3B | ep=8    |    4Ki |                2Ki |    2 |               13.7% |             34.41ms |               12.91ms |          38% |
| Qwen3-30B-A3B | ep=8    |    8Ki |                4Ki |    1 |               28.7% |             56.08ms |               52.64ms |          94% |
| Qwen3-30B-A3B | ep=8    |    4Ki |                2Ki |    1 |               33.5% |             30.23ms |               29.45ms |          97% |

Over 4 nodes the all-to-alls alone took about 10 times as long as over 1 node, and 3.2 to 3.5 times as long as the compute alone. 24 of the 32 GPUs that each GPU sends to are on other nodes, so 42GB/s to 44GB/s per GPU left its node, close to the 50GB/s of the 400Gbps NIC that each GPU has. With so little compute to overlap with, 80% of the communication stayed exposed even with 2 micro-batches.

Here are those steps over 1 node and over 4, split into phases:

![comm-compute-overlap-bench ep over 1 and 4 nodes](benchmarks/images/comm-compute-overlap-ep-1-vs-4-nodes-8xb200.png)

The compute stayed the same, and over 4 nodes the steps took 3.2 to 3.3 times as long as over 1 node, with one micro-batch or two.

#### Optimized expert parallelism

The `ep` pattern measures expert parallelism the basic way, as Megatron-LM's `alltoall` token dispatcher runs it: NCCL `all_to_all` calls that the CPU launches, that run on SMs the compute can't use meanwhile, and that send each of a token's top_k copies on its own - twice to the same GPU when 2 of its experts are there, and over the inter-node network once per expert on another node rather than once per node. The notable libraries below were written for MoE's dispatch and combine, and expose less of that communication in 4 ways: they send fewer bytes, they start the transfers from the GPU, they leave more of the SMs to the compute, and some fuse the communication into the expert compute. Only DeepEP was measured here, over 1 node, in [DeepEP measured on a single node](#deepep-measured-on-a-single-node).

Here is each of them and what it does differently from the `ep` pattern:

- **[DeepEP](https://github.com/deepseek-ai/DeepEP)** - DeepSeek's library. Its high-throughput kernels, for training and prefill, send each token over RDMA once to each node it's routed to and forward it to its experts' GPUs over NVLink, so the inter-node network carries each token once per node, and they can dispatch in FP8, half the bytes of bf16. Its low-latency kernels, for decoding, have the GPU post the RDMA writes itself, and with `return_recv_hook` the transfer runs on the NIC while the compute keeps all the SMs. More on it in [Other collective libraries](README.md#other-collective-libraries).
- **[Hybrid-EP](https://developer.nvidia.com/blog/optimizing-communication-for-mixture-of-experts-training-with-hybrid-expert-parallel/)** - NVIDIA's dispatch and combine for Megatron-Core's flex dispatcher, which DeepEP can also back. It copies over NVLink with TMA instructions, has the GPU post the RDMA writes, streams the tokens in small chunks through the NVLink and RDMA stages at once, and takes fewer SMs than DeepEP, which NVIDIA reported made DeepSeek-V3 training about 14% faster.
- **[NCCL EP](https://github.com/NVIDIA/nccl/tree/master/contrib/nccl_ep)** - dispatch and combine inside NCCL, on NCCL's device API: its high-throughput mode gathers a node's tokens over NVLink before sending them over RDMA, its low-latency mode sends straight to the experts' GPUs, and both are started from the GPU, while keeping NCCL's topology detection and network plugins.
- **[UCCL-EP](https://arxiv.org/abs/2512.19849)** ([code](https://github.com/uccl-project/uccl/tree/main/ep)) - DeepEP's dispatch and combine on hardware DeepEP doesn't run on, such as AWS EFA and Broadcom NICs and AMD GPUs, with CPU threads posting the RDMA writes for the GPU. Its authors measured up to 2.1 times the dispatch and combine throughput of the best other option on EFA.
- **TensorRT-LLM's [one-sided NVLink all-to-all](https://nvidia.github.io/TensorRT-LLM/blogs/tech_blog/blog18_Optimizing_MoE_Communication_with_One_Sided_AlltoAll_Over_NVLink.html)**, also in FlashInfer - for one NVLink domain, such as 8 B200s or the 72 GPUs of a GB200 NVL72 rack: each GPU maps the others' memory, and each kernel only writes to it or only reads from it, with no send and receive handshake, sending each token once per GPU.
- **[Mixture-of-Kittens](https://github.com/cursor/mixture-of-kittens)** - Cursor's MoE training kernel for GB200 and GB300 NVL72 racks, which runs dispatch, the experts and combine, forward and backward, as one kernel with no CPU-GPU synchronization. A third or less of the SMs pull each small batch of tokens from the GPUs that hold them with TMA loads, which is enough to fill NVLink, and signal the rest of the SMs, which compute the experts on it while the next one arrives, through a fixed-size ring buffer rather than a buffer for all the tokens. Cursor [measured](https://cursor.com/blog/mixture-of-kittens) up to 2.37 times the MXFP8 forward throughput of the fastest of DeepEP and Hybrid-EP on GB300 NVL72 racks.
- **[COMET](https://arxiv.org/abs/2502.19811)** ([code](https://github.com/bytedance/flux)) - ByteDance's fusion of the dispatch and combine into the expert matmuls, which splits the thread blocks between matmul and NVSHMEM communication, so that each tile of tokens is computed as soon as it arrives. Its authors measured MoE layers up to 1.96 times faster.

The schedule can also give the all-to-alls more compute to overlap with, of which the `micro_batches=2` setting of the `ep` pattern is the simplest form. [DualPipe](https://github.com/deepseek-ai/DualPipe) runs one micro-batch's all-to-alls during another's forward or backward compute in a bidirectional pipeline, and Megatron-Core's `--overlap-moe-expert-parallel-comm` merges the forward and backward of adjacent micro-batches to do the same. [Megatron-Core's MoE guide](https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/features/moe.html) lists both, along with running the shared experts during the all-to-alls.

#### DeepEP measured on a single node

The `ep` pattern's `dispatcher=deepep` setting runs [DeepEP](https://github.com/deepseek-ai/DeepEP)'s dispatch and combine in place of the all-to-alls, if DeepEP is installed - no other pattern or setting needs it. Its dispatch sends each token once to each GPU that has any of its experts, and its kernels copy the token into the rows of each of those experts there, and in the combine sum the experts' weighted outputs back into one row per token. The `all_to_all` dispatcher, the default `dispatcher=nccl`, does that work in its compute: it copies each token once per expert before the dispatch, sorts the copies it receives by expert before the expert matmuls and back after them, and sums each token's copies after the combine.

The DeepEP measured here is version 2.5.0, built from commit [f6aa38f](https://github.com/deepseek-ai/DeepEP/commit/f6aa38fe06cd4a0489e7730365d4e0114970a2f3) of 2026-10-21, whose kernels run on NCCL's GPU-initiated networking and are compiled when first used. Both dispatchers below ran on NCCL 2.32.6, as this DeepEP needs a newer NCCL than PyTorch's own 2.30.7, and DeepEP gave its kernels 32 of each B200's 148 SMs.

Here is Qwen3-30B-A3B over 1 node with each dispatcher, at the token counts and sequence lengths of the `ep=8` table above, sorted by step time, ascending. Each row is the median of 3 runs:

| dispatcher   | tokens | sequence<br>length | mbs  | step<br>ms | compute<br>alone<br>ms | comm<br>alone<br>ms | exposed<br>comm<br>ms | comm<br>cost |
| :----------- | -----: | -----------------: | ---: | ---------: | ---------------------: | ------------------: | --------------------: | -----------: |
| DeepEP       |    4Ki |                2Ki |    2 |    98.30ms |                81.17ms |             31.24ms |               17.14ms |          55% |
| DeepEP       |    4Ki |                2Ki |    1 |   101.63ms |                75.67ms |             27.73ms |               25.96ms |          94% |
| `all_to_all` |    4Ki |                2Ki |    2 |   107.14ms |                94.72ms |             34.26ms |               12.42ms |          36% |
| `all_to_all` |    4Ki |                2Ki |    1 |   117.32ms |                87.75ms |             30.32ms |               29.56ms |          98% |
| DeepEP       |    8Ki |                4Ki |    2 |   193.75ms |               165.14ms |             55.07ms |               28.60ms |          52% |
| DeepEP       |    8Ki |                4Ki |    1 |   207.64ms |               160.70ms |             51.62ms |               46.93ms |          91% |
| `all_to_all` |    8Ki |                4Ki |    2 |   211.76ms |               190.20ms |             60.64ms |               21.55ms |          36% |
| `all_to_all` |    8Ki |                4Ki |    1 |   236.36ms |               183.46ms |             56.29ms |               52.90ms |          94% |

The `all_to_all` steps took within 0.2% of the time of those in the `ep=8` table above, which ran on NCCL 2.30.7.

DeepEP's steps took 8% to 13% less time than the `all_to_all` ones, and with 1 micro-batch less than the `all_to_all` ones with 2. Most of that came from the compute alone, 12% to 14% shorter without the `all_to_all` dispatcher's copies, sorts and sums, while DeepEP's dispatch and combine alone, which do that work in their kernels, still took 8% to 9% less time than the all-to-alls.

With 2 micro-batches, though, DeepEP exposed more of its communication than the all-to-alls: 28.60ms against 21.55ms at 8Ki tokens, and 17.14ms against 12.42ms at 4Ki, so its steps gained less than its compute alone did. These runs don't show why. The SMs aren't the cause: with 16 or 64 SMs instead of 32 the 8Ki-token step took ~194ms and ~195ms, and with 16 its dispatch and combine alone took 23% longer.

Over 1 node DeepEP's inter-node savings don't apply: across nodes it sends each token over the network once to each node of its experts, rather than once per expert, and that is where the `ep=32` all-to-alls above exposed 80% of their communication even with 2 micro-batches. That wasn't measured here.

### Pipeline parallelism's exposed communication

Pipeline parallelism exposed 1.5% of the compute alone or less over 1 node, with its sends and receives overlapped, and about 4% without, while its pipeline bubble cost 9% to 20%. Across 2 nodes it exposed 3.2% or less with them overlapped and up to 5.9% without, and the bubble cost the same as over 1 node.

Megatron-LM's interleaved schedule runs in 3 phases on each GPU: warmup runs the forwards of the first micro-batches, 1F1B alternates one micro-batch's forward with another's backward, and cooldown runs the remaining backwards. Each send moves one micro-batch's activations, or their gradient, to one other GPU. With `overlap_p2p_comm=1`, Megatron-LM's default with virtual stages, each send and receive is queued as soon as its tensor or buffer is ready, and waited for only before the compute that needs it, while with 0 they're batched and waited for after each forward, or each forward and backward. [Llama 3](https://arxiv.org/abs/2407.21783) 405B was trained with this schedule over 16 pipeline stages, and its authors found that the asynchronous sends and receives considerably sped up training. [DeepSeek-V3](https://arxiv.org/abs/2412.19437) was trained over 16 pipeline stages too, with [DualPipe](https://github.com/deepseek-ai/DualPipe), which runs one micro-batch's forward next to another's backward mainly to overlap the expert-parallel all-to-alls with the compute.

The `pp` pattern sets NCCL up lazily, as Megatron-LM does. With `init_process_group`'s `device_id`, which the other patterns pass, PyTorch runs each unbatched send and receive of a group in order with all the group's other operations, and the sends and receives alone took 4.8 times as long.

Here is `pp` over 1 node with `pp=8`, 32 layers of Llama-3.1-8B, and micro-batches of one sequence each, sorted by compute slowdown, ascending:

| virtual<br>stages | micro-<br>batches | tokens | overlap | bubble | compute<br>slowdown | comm<br>alone<br>ms | exposed<br>comm<br>ms | comm<br>cost |
| ----------------: | ----------------: | -----: | ------: | -----: | ------------------: | ------------------: | --------------------: | -----------: |
|                 2 |                16 |    8Ki |       1 |  19.7% |                0.8% |             12.96ms |                6.10ms |          47% |
|                 2 |                16 |    4Ki |       1 |  19.2% |                0.9% |              7.57ms |                3.27ms |          43% |
|                 2 |                32 |    4Ki |       1 |   8.9% |                1.0% |             15.00ms |                7.28ms |          49% |
|                 4 |                16 |    4Ki |       1 |   8.9% |                1.5% |             14.13ms |                5.44ms |          38% |
|                 2 |                16 |    8Ki |       0 |  20.1% |                4.1% |             41.51ms |               33.01ms |          80% |
|                 2 |                16 |    4Ki |       0 |  18.8% |                4.4% |             21.19ms |               16.33ms |          77% |

Notes:
- tokens: per micro-batch.
- overlap: the `overlap_p2p_comm` setting.
- bubble: how much longer the trial with 1-element sends took than the compute alone, as a percentage of the compute alone.
- exposed comm: how much longer the overlapped step took than the trial with 1-element sends, so that it doesn't count the bubble.

With the sends and receives overlapped, the bubble cost the steps 6 to 26 times as much time as the exposed communication. With 2 virtual stages and 16 micro-batches it took 19% to 20% of the compute alone, a little under the 21.9% that (pp - 1) / (micro_batches * virtual_stages) gives, and 4 virtual stages or 32 micro-batches each halved it, to 8.9% against the formula's 10.9%. 4 virtual stages send twice as many activations, so the exposed communication grew from 3.27ms to 5.44ms, but the step still took 7.4% less time.

Batching the sends and receives with `overlap_p2p_comm=0` exposed 5 to 5.4 times as much communication as overlapping them, and made the steps 3.3% to 3.5% longer.

#### Pipeline parallelism measured across nodes

Over 1 node each send crossed NVLink. Across nodes, where the pipeline stages usually are - Llama 3 put each tensor-parallel group of 8 GPUs within a node, so each of its 16 pipeline stages was on another node - each send crosses the inter-node network.

The `pp` pattern lays its groups out as Megatron-LM does, whose default order of the parallelisms puts pipeline parallelism outermost, so that the ranks of a group are the world size divided by `pp` apart. Over 2 nodes, 16 GPUs:

- `pp=2`: the ranks of each group are 8 apart, so each stage is on its own node and every send crosses the nodes.
- `pp=8`: the ranks are 2 apart, so stages 0 to 3 are on one node and 4 to 7 on the other, and 2 of each group's 8 GPUs send to the other node: stage 3 to stage 4, and stage 7 to stage 0 for the next chunk.

Over 1 node `pp=2` has 4 groups of 2 GPUs, the ranks of each 4 apart.

Here is `pp` over 2 of the same 8x B200 nodes, with 8 400Gbps [EFA](README.md#efa) NICs per node between them (`torch=2.14.0+cu130`, `nccl=2.30.7`), and next to each `pp=2` row the same over 1 node, measured in the same run, 32 layers of Llama-3.1-8B, sorted by `pp`, tokens and overlap. The 1-node `pp=8` rows to compare with are in the table above:

| nodes | pp   | virtual<br>stages | micro-<br>batches | tokens | overlap | bubble | compute<br>slowdown | comm<br>alone<br>ms | exposed<br>comm<br>ms | comm<br>cost |
| ----: | ---: | ----------------: | ----------------: | -----: | ------: | -----: | ------------------: | ------------------: | --------------------: | -----------: |
|     1 |    2 |                 2 |                16 |    4Ki |       1 |   2.3% |                0.4% |              3.69ms |                6.38ms |         173% |
|     2 |    2 |                 2 |                16 |    4Ki |       1 |   2.6% |                0.3% |             69.45ms |                4.90ms |           7% |
|     1 |    2 |                 2 |                16 |    4Ki |       0 |   3.0% |                0.3% |              6.11ms |                4.45ms |          73% |
|     2 |    2 |                 2 |                16 |    4Ki |       0 |   3.1% |                2.0% |             77.07ms |               30.21ms |          39% |
|     1 |    2 |                 2 |                16 |    8Ki |       1 |   2.6% |                0.1% |              6.75ms |                4.23ms |          63% |
|     2 |    2 |                 2 |                16 |    8Ki |       1 |   2.7% |                0.3% |            139.81ms |               11.18ms |           8% |
|     1 |    2 |                 2 |                16 |    8Ki |       0 |   3.0% |                0.2% |             10.99ms |                7.06ms |          64% |
|     2 |    2 |                 2 |                16 |    8Ki |       0 |   3.0% |                1.7% |            156.00ms |               56.55ms |          36% |
|     2 |    8 |                 2 |                16 |    4Ki |       1 |  18.7% |                2.6% |             71.36ms |                9.73ms |          14% |
|     2 |    8 |                 2 |                16 |    4Ki |       0 |  19.8% |                5.9% |             67.39ms |               22.01ms |          33% |
|     2 |    8 |                 2 |                16 |    8Ki |       1 |  20.0% |                3.2% |            142.05ms |               25.88ms |          18% |

The columns are those of the table above, and `pp` is the pipeline-parallel degree.

With `pp=2` and the sends overlapped, the sends took 19 and 21 times as long alone across the nodes as over 1 node, 69.45ms against 3.69ms at 4Ki tokens and ~140ms against 6.75ms at 8Ki, and they still exposed only 4.90ms and 11.18ms, 0.3% of the compute alone at both token counts.

Over 1 node the `pp=2` sends were so short, 3.69ms to 10.99ms in steps of 1.5s to 3.3s, that their comm cost, up to 173%, compares a few milliseconds with a few milliseconds.

Batching the sends with `overlap_p2p_comm=0` mattered more across the nodes. With `pp=2` it exposed 5 to 6 times as much as overlapping them, 30.21ms against 4.90ms at 4Ki tokens and 56.55ms against 11.18ms at 8Ki, and made the steps 2.0% and 1.6% longer. 25.93ms of the 30.21ms were exposed in the 1F1B phase. Over 1 node, batching the `pp=2` sends exposed 4.45ms, no more than overlapping them.

With `pp=8`, where 2 of each group's 8 GPUs sent to the other node, the sends took 9 and 11 times as long alone as over 1 node with them overlapped, 71.36ms against 7.57ms at 4Ki tokens and ~142ms against 12.96ms at 8Ki, and exposed 3 and 4 times as much: 9.73ms against 3.27ms and 25.88ms against 6.10ms, 2.6% and 3.2% of the compute alone. Each of its chunks has 2 layers, against 8 with `pp=2`, so each send has a quarter as much compute to overlap with. Batched, the `pp=8` sends exposed 22.01ms against 16.33ms over 1 node, 5.9% of the compute alone against 4.4%.

The bubble was the same across the nodes as over 1 node: 2.6% to 3.1% with `pp=2`, against 2.3% to 3.0% over 1 node and the 3.1% that (pp - 1) / (micro_batches * virtual_stages) gives, and 18.7% to 20.0% with `pp=8`, against 18.8% to 20.1% in the table above. So crossing the nodes cost only the exposed communication.

## Trading collective speed for compute: CTA policy

NCCL's [CTA policy](README.md#cta-policy) sets how many SMs a collective takes from the compute running next to it: `default` as many as give the collective its best speed, `efficiency` the fewest that still give it a decent one, and `zero` none for `all_gather` and `all_to_all`, which it runs on the copy engines, the GPU's direct memory access (DMA) engines, when given symmetric memory. torch-dist-bench and comm-compute-overlap-bench set it with `--cta-policy`, and run the collectives on symmetric memory with `--sym-mem`. Here is what each policy cost the collectives and the compute on an 8x B200 node.

On this node, over NVLink, try `--cta-policy zero` with `--sym-mem` when compute-bound kernels, such as matmuls, spend much of their time next to a collective that NCCL runs on many SMs, like `all_to_all`, with payloads from 256MiB up: it frees the SMs for the compute, while the collective's busbw may rise or fall. `efficiency` matched `default` for both the collectives and the compute. In a whole step the gain can be smaller, larger, or come from elsewhere than the SMs, as the training steps at the end of this section show, so measure the step itself.

On that node (`torch=2.14.0+cu130`, `nccl=2.30.7`), in an nsys trace of a 256MiB `all_gather` with `--sym-mem`, `--cta-policy zero` replaced its 3-SM kernel with peer-to-peer memory copies. Here is the busbw that torch-dist-bench measured for each collective alone with `--sym-mem` under each CTA policy, sorted by payload, ascending:

`all_gather`:

| payload |  `default` | `efficiency` |     `zero` |
| ------: | ---------: | -----------: | ---------: |
|    1MiB |  59.09GBps |    58.94GBps |  13.25GBps |
|   16MiB | 390.40GBps |   389.40GBps | 150.25GBps |
|  256MiB | 602.75GBps |   602.70GBps | 522.47GBps |
|  512MiB | 620.47GBps |   618.71GBps | 623.62GBps |
|    1GiB | 680.27GBps |   683.46GBps | 681.25GBps |
|   16GiB | 748.45GBps |   748.80GBps | 748.45GBps |

`all_to_all`:

| payload |  `default` | `efficiency` |     `zero` |
| ------: | ---------: | -----------: | ---------: |
|    1MiB |  38.85GBps |    38.82GBps |  13.11GBps |
|   16MiB | 327.04GBps |   326.23GBps | 150.19GBps |
|  256MiB | 583.22GBps |   583.58GBps | 517.33GBps |
|  512MiB | 588.99GBps |   589.17GBps | 612.96GBps |
|    1GiB | 643.84GBps |   643.88GBps | 679.22GBps |
|   16GiB | 659.13GBps |   659.16GBps | 748.82GBps |

The copy engines are slower to start, about 70µs against 12µs to 17µs on SMs, so up to 256MiB both collectives lost busbw under `zero`. With `--sym-mem` alone NCCL moves `all_gather` to the copy engines from 320MiB up, which is why from 512MiB up its `default` and `zero` columns match, while `all_to_all` stays on 32 SMs unless `zero` is given, and from 512MiB up it ran faster on the copy engines. `efficiency` changed nothing on this node: every collective stayed within the run-to-run noise of `default`, and kept its SMs.

torch-dist-bench times the collectives alone, so it doesn't show how much faster the compute runs with the SMs that a policy frees. The `contention` pattern of [comm-compute-overlap-bench.py](benchmarks/README.md#comm-compute-overlap-bench) does: with its `calls=auto` setting it queues one collective after another on one stream for about 20ms, next to about 20ms of bf16 8192x8192x8192 matmuls on another stream, and times each by itself and both together, e.g. with `--pattern contention --sym-mem --cta-policy zero --set collective=all_to_all,kernel=matmul,calls=auto`. Under `zero` the host couldn't queue collectives of 64MiB or less as fast as the copy engines ran them, so the 16MiB and 64MiB rows come from trials of 5ms and 10ms, set with `kernel_ms`, under every policy.

Here is how much longer the matmuls took next to each collective than by themselves, with `--sym-mem`, under each CTA policy, each the mean of 2 runs unless the cell gives a range, sorted by payload, ascending:

`all_to_all`:

| payload | `default` | `efficiency` | `zero` |
| ------: | --------: | -----------: | -----: |
|   16MiB |  0.6-8.0% |     7.4-8.2% |   0.3% |
|   64MiB |  3.7-8.2% |     4.2-8.5% |   0.6% |
|  256MiB |     10.3% |        10.3% |   2.1% |
|  512MiB |     13.6% |        13.7% |   4.6% |
|    1GiB |     17.8% |        17.7% |   5.3% |
|    4GiB |     20.1% |        20.2% |   7.4% |

`all_gather`:

| payload | `default` | `efficiency` | `zero` |
| ------: | --------: | -----------: | -----: |
|   16MiB |      2.8% |         2.8% |   0.2% |
|   64MiB |      0.5% |         0.5% |   0.6% |
|  256MiB |      4.3% |         4.4% |   2.2% |
|  512MiB |      4.4% |         4.4% |   4.5% |
|    1GiB |      5.4% |         5.5% |   5.4% |
|    4GiB |      7.3% |         7.7% |   7.5% |

The ranges are over 6 runs of each, which differed for reasons these runs don't show. From 256MiB up, `zero` cut the matmuls' slowdown next to `all_to_all` by two thirds or more, by moving it off its 32 SMs, but not to nothing: from 512MiB up the matmuls took 4.4% to 7.7% longer next to either collective on the copy engines, the more the larger the collective, for reasons these runs don't show either.

Here is the busbw of each collective while it overlapped with the matmuls, in the same runs, sorted by payload, ascending:

`all_to_all`:

| payload |  `default` | `efficiency` |     `zero` |
| ------: | ---------: | -----------: | ---------: |
|   16MiB | 173.79GBps |   170.33GBps | 117.83GBps |
|   64MiB | 271.78GBps |   271.23GBps | 252.10GBps |
|  256MiB | 386.93GBps |   386.60GBps | 366.10GBps |
|  512MiB | 424.55GBps |   420.64GBps | 439.43GBps |
|    1GiB | 504.36GBps |   507.51GBps | 462.32GBps |
|    4GiB | 562.58GBps |   560.85GBps | 526.93GBps |

`all_gather`:

| payload |  `default` | `efficiency` |     `zero` |
| ------: | ---------: | -----------: | ---------: |
|   16MiB | 208.26GBps |   208.82GBps | 119.25GBps |
|   64MiB | 298.18GBps |   297.49GBps | 254.21GBps |
|  256MiB | 386.92GBps |   386.63GBps | 366.20GBps |
|  512MiB | 442.73GBps |   442.65GBps | 438.02GBps |
|    1GiB | 465.99GBps |   467.63GBps | 463.10GBps |
|    4GiB | 507.47GBps |   538.69GBps | 535.20GBps |

The collectives paid for leaving the SMs to the matmuls: `zero` cost both of them busbw up to 256MiB, the most at 16MiB, where the copy engines' slower start dominates, and `all_to_all` also from 1GiB up. The 4GiB `all_gather` varied by up to 23GBps over 5 runs of each policy, so the gap between its `default` cell and the other two is noise.

Here is how much longer a memory-bound kernel, the bf16 elementwise copy of 1GiB that the pattern runs with `kernel=copy`, took next to each collective than by itself, sorted by payload, ascending:

`all_to_all`:

| payload | `default` | `efficiency` | `zero` |
| ------: | --------: | -----------: | -----: |
|   16MiB |      2.1% |         2.3% |   0.7% |
|   64MiB |      6.8% |         6.7% |   1.9% |
|  256MiB |     13.5% |        14.3% |   6.7% |
|  512MiB |     18.2% |        18.2% |  10.2% |
|    1GiB |     20.2% |        20.2% |  14.6% |
|    4GiB |     21.7% |        21.7% |  20.5% |

`all_gather`:

| payload | `default` | `efficiency` | `zero` |
| ------: | --------: | -----------: | -----: |
|   16MiB |      0.8% |         0.8% |   0.7% |
|   64MiB |      3.1% |         3.0% |   1.8% |
|  256MiB |     10.2% |        10.2% |   7.0% |
|  512MiB |     10.8% |        10.8% |  10.8% |
|    1GiB |     14.6% |        14.6% |  14.6% |
|    4GiB |     20.9% |        21.4% |  20.6% |

Next to the copy `zero` helped less than next to the matmuls, as the copy engines need the same memory bandwidth as the copy. `efficiency` matched `default` throughout, as it did for the collectives alone.

With the pattern's default of `calls=1`, a single collective next to 20ms of matmuls, the matmuls took as long as by themselves up to 128MiB under every policy, and at most 5.8% longer at 4GiB.

In whole training steps, with 32 layers of Llama-3.1-8B and activation checkpointing, here is the communication each step exposed under each CTA policy, with and without `--sym-mem`. The `ds-zero3` rows with `default` and `zero` under `--sym-mem` are the mean of 3 runs, with their range in brackets; the other rows are 1 run each:

| pattern | `--sym-mem` | CTA policy | 32Ki tokens per GPU | 64Ki tokens per GPU |
| :--- | :--- | :--- | ---: | ---: |
| `fsdp` | no | `default` | 29.23ms | 37.07ms |
| `fsdp` | yes | `default` | 29.37ms | 25.84ms |
| `fsdp` | yes | `efficiency` | 22.19ms | 17.33ms |
| `fsdp` | yes | `zero` | 18.57ms | 14.63ms |
| `ds-zero3` | no | `default` | 61.42ms | 209.39ms |
| `ds-zero3` | yes | `default` | 14.82ms (14.47-15.02) | 31.70ms (26.16-36.93) |
| `ds-zero3` | yes | `efficiency` | 20.05ms | 23.74ms |
| `ds-zero3` | yes | `zero` | 12.75ms (9.22-17.98) | 16.97ms (7.82-23.81) |

By their compute alone the steps took about 2.86s with 32Ki tokens and 7.86s with 64Ki, so with `--sym-mem` no policy exposed more than 1.0% of a step. The policies differed by 2ms to 15ms, at most 0.4% of a step, which is about as much as `ds-zero3`'s exposed communication varied between its own runs of one policy, up to 16ms. What moved `ds-zero3` was `--sym-mem` itself, from 61ms to 15ms at 32Ki tokens and from 209ms to 32ms at 64Ki. `fsdp` gained from `--sym-mem` only at 64Ki tokens, from 37ms to 26ms.

So on this node, over NVLink, try `--cta-policy zero` with `--sym-mem` when a collective that NCCL runs on many SMs, like `all_to_all`, runs next to compute-bound kernels for much of their time, with payloads from 256MiB up: it frees the SMs for the compute, while the collective's busbw may rise or fall. With smaller payloads the matmuls gain too, but the collectives lose more busbw, as the copy engines are slower to start. In a whole step the gain can be smaller, larger, or come from elsewhere than the SMs, as `fsdp` and `ds-zero3` show, so measure the step itself with `comm-compute-overlap-bench.py`'s patterns. None of this was measured across nodes.

Whichever limit and policy a communicator gets, NCCL applies them to every collective for the whole run, and picks the CTAs under them from the collective's size and the topology, without knowing what compute runs next to it. But the best split of the SMs between communication and compute changes with the workload - the same 8-CTA limit made DDP's step faster with 32Ki tokens per GPU and slower with 64Ki in [DDP's exposed communication](#ddps-exposed-communication) - so a configuration that adapts to the workload is likely to do better than any fixed one, in training and in inference alike.

A few systems already adapt the split between communication and compute for their own fused kernels:

- [COMET](https://arxiv.org/abs/2502.19811), ByteDance's MoE kernel system, which ByteDance says runs on its large clusters, picks one of several precompiled kernels by the input's shape: on H100 its best number of communication thread blocks (CTAs), out of H100's 132 SMs, rose from 18 to 26 as the sequence grew from 4Ki to 16Ki tokens at TP=8, and was 46 at TP=4 with EP=2.
- [ParallelKittens](https://arxiv.org/abs/2511.13940) searches for the best split for each input size, and found that smaller inputs need proportionally more SMs for communication.
- [mKernel](https://github.com/uccl-project/mKernel) rebalances the split while its kernel runs, from how fast each side progresses.

More such solutions keep appearing, so look for one that fits your stack, and until one adapts the split for you, measure a few CTA limits for each shape your job runs, by the whole step or the per-token latency rather than by the collective alone.

## Further reading

- [Characterizing Compute-Communication Overlap in GPU-Accelerated Distributed Deep Learning: Performance and Power Implications](https://arxiv.org/abs/2507.03114) - measured overlapped compute running 18.9% slower on average than alone, and up to 40% slower, on A100, H100, MI250 and MI210 GPUs.
- [Optimizing ML Concurrent Computation and Communication with GPU DMA Engines](https://arxiv.org/abs/2412.14335) - runs `all_gather` and `all_to_all` on the copy engines of AMD MI300X GPUs, leaving the SMs to the compute, as NCCL's [CTA policy](README.md#cta-policy) `zero` does on NVIDIA GPUs.
