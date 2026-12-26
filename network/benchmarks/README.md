# Networking Benchmarks

## Tools

<a id="all_reduce-benchmark"></a>

### torch-dist-bench

[torch-dist-bench.py](torch-dist-bench.py) - a tool to benchmark the real network bandwidth and latency while performing `all_reduce` and [other collectives](#other-collectives), over a range of payloads. This is useful for finding out what one gets in reality as compared to the advertised spec. Somewhat similar to [nccl-tests](#nccl-tests), but requires just PyTorch to run. You want to use this benchmark if your application uses NCCL collectives via `torch.distributed`, and `nccl-tests` if you write CUDA NCCL kernels. This benchmark calls the collectives the way your program does: through PyTorch, which runs some of them with different NCCL calls than `nccl-tests` does, e.g. `scatter` and `batch_isend_irecv` - see [Other collectives](#other-collectives) - and with `--with-host-overhead` it also includes PyTorch's per-call host overhead of some 20-30µs, which at small payloads is about as long as the collective itself.

footnote: Its previous incarnation was known as `all_reduce_bench.py` as it measured just the all-reduce collective.

On 4 8x B200 nodes (`torch=2.14.1+cu130`, `cuda=13.0`, `nccl=2.30.7`, 30 seconds for the whole sweep) it gives us:
```
The average bandwidth and the per-call latency of all_reduce over 32 ranks (at least 5 warmups / 20 trials, up to 10 queued calls per trial):

| payload |   busbw    |   algbw    |              latency              | calls |
|         |            |            |   median  |    p99    |    mean   |       |
| ------: | ---------: | ---------: | --------: | --------: | --------: | ----: |
|      8B |            |            |    81.9us |    88.0us |    81.9us |   810 |
|     16B |            |            |    81.6us |    89.4us |    81.7us |   828 |
|     32B |            |            |    82.0us |    91.8us |    82.2us |   783 |
|     64B |            |            |    82.5us |    92.7us |    82.8us |   783 |
|    128B |            |            |    83.0us |    89.8us |    83.3us |   792 |
|    256B |            |            |    83.9us |    94.5us |    83.9us |   774 |
|    512B |            |            |    84.1us |    98.5us |    84.8us |   783 |
|    1KiB |            |            |    85.4us |    90.1us |    85.6us |   810 |
|    2KiB |            |            |    89.5us |    95.3us |    89.7us |   738 |
|    4KiB |            |            |    99.3us |   105.1us |    99.3us |   666 |
|    8KiB |            |            |   102.3us |   114.8us |   102.4us |   765 |
|   16KiB |            |            |   102.4us |   118.8us |   103.9us |   711 |
|   32KiB |   0.64GBps |   0.33GBps |   104.5us |   119.7us |   105.4us |   738 |
|   64KiB |   1.27GBps |   0.65GBps |   106.5us |   123.8us |   107.2us |   504 |
|  128KiB |   2.35GBps |   1.21GBps |   114.6us |   130.6us |   115.1us |   252 |
|  256KiB |   4.20GBps |   2.17GBps |   128.1us |   138.3us |   128.4us |   126 |
|  512KiB |   6.99GBps |   3.61GBps |   151.7us |   168.2us |   153.2us |   126 |
|    1MiB |  12.78GBps |   6.60GBps |   165.9us |   187.0us |   167.0us |   153 |
|    2MiB |  21.84GBps |  11.27GBps |   193.1us |   205.1us |   193.8us |   162 |
|    4MiB |  31.49GBps |  16.25GBps |   261.3us |   281.2us |   262.9us |   171 |
|    8MiB |  50.40GBps |  26.01GBps |   331.8us |   344.1us |   332.7us |   144 |
|   16MiB |  73.17GBps |  37.77GBps |   452.7us |   469.2us |   454.2us |   180 |
|   32MiB | 142.79GBps |  73.70GBps |   473.2us |   498.5us |   474.8us |   162 |
|   64MiB | 198.44GBps | 102.42GBps |   686.2us |   709.2us |   688.0us |   180 |
|  128MiB | 258.60GBps | 133.47GBps |  1027.2us |  1068.6us |  1029.2us |   140 |
|  256MiB | 279.38GBps | 144.20GBps |  1961.0us |  2112.0us |  1960.1us |    60 |
|  512MiB | 310.01GBps | 160.00GBps |  3428.2us |  3822.2us |  3452.6us |    20 |
|    1GiB | 365.47GBps | 188.63GBps |  5801.0us |  5926.7us |  5806.3us |    20 |
|    2GiB | 371.07GBps | 191.52GBps | 11307.0us | 11423.6us | 11319.9us |    20 |
|    4GiB | 374.44GBps | 193.26GBps | 22362.0us | 22451.0us | 22376.0us |    20 |
|    8GiB | 375.75GBps | 193.93GBps | 44532.8us | 44775.3us | 44549.5us |    20 |
|   16GiB | 376.17GBps | 194.15GBps | 88813.6us | 89220.5us | 88832.0us |    20 |
```

Read the normalized `busbw` column rather than `algbw` - [PERFORMANCE.md](https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md#bandwidth) explains why. Like `nccl-tests`, the benchmark measures a unidirectional bandwidth, so compare it against the advertised unidirectional peak throughput, not the bidirectional (duplex) one.

And if you have the `matplotlib` pip package installed, it also creates a plot:

![all-reduce-bench-plot 4x 8x B200 nodes](images/all-reduce-bench-plot-4n.png)


Here is the same benchmark on a single 8x H200 node (`torch=2.14.0+cu130`, `cuda=13.0`, `nccl=2.30.7`, 5 warmup and 20 trial iterations per payload, 13 seconds for the whole sweep):

![all-reduce-bench-plot 8x H200](images/all-reduce-bench-plot-8xh200.png)

Note the linear y-axis compresses everything below ~100GBps into the bottom of the plot, so the small-payload end is easier to read off the `default` column of the table in [How the bandwidth is measured](#how-the-bandwidth-is-measured), measured on the same node, than off the curve. That end shows why frameworks like PyTorch's [DDP](../exposed-communication.md#data-parallel-patterns) and DeepSpeed reduce many gradients together in one bucket, increasing the payload, and what a bucket far below their defaults costs - DDP's default 25MiB bucket is already near the table's 32MiB row, at ~301GBps. The table's sweep tops out at ~482GBps, which is *above* the 450GBps unidirectional [NVLink 4](../README.md#nvlink) spec rather than below it; see [SHARP](../README.md#sharp) for why, and for what the same node measures with it disabled.

[Inter-node speed depends on intra-node speed](../README.md#inter-node-speed-depends-on-intra-node-speed) explains why a 4-node benchmark (32 ranks) tops out at ~376GBps when a single node (8 ranks) of the same B200s reaches ~839GBps, and how much of each NIC's bandwidth that uses.

For launching examples please see the top of [torch-dist-bench.py](torch-dist-bench.py). You can interrupt the benchmark with Ctrl-C, and it'll still report the results it measured up to that point.

For the all-reduce `busbw` to expect on a well-tuned network, and how much bandwidth training needs, see [Real network throughput](../README.md#real-network-throughput) and [How much inter-node bandwidth training needs](../README.md#how-much-inter-node-bandwidth-training-needs).

To check the stability of all-reduce over time, rather than averaging the results, you can profile a single payload size with these 2 flags `--profile-stability --payload-size-in-gib 0.5` (change the last value to the desired payload size in GiB). Beware that a typical ML workload doesn't call all-reduce back to back non-stop so this approach puts the network through a stress test, which is a somewhat non-typical workload. But it can still show if the network has issues with sustained load. Here is an example of a plot generated on a 8x B200 with a payload of 2GiB:

![all-reduce-bench 2GiB profile](images/all-reduce-bench-profile-2gib.png)

#### Running on multiple nodes

On CSPs that have enabled [SLURM Pyxis Container Plugin](https://github.com/NVIDIA/pyxis), such as CoreWeave, Crusoe, AWS, Oracle, Azure, GCP, etc, `torch-dist-bench.py` can be easily ran & reproduced via the following command:
```bash
sbatch -n <num_of_nodes> ./torch-dist-bench-pyxis.sbatch
```

Usually benchmarking at least 4 nodes is recommended, but, of course, if you already have access to all the nodes you will be using during the training, benchmark using all of the nodes.

For how far a 4-node result carries over to many more nodes, see [Extrapolating benchmark results from several nodes to many](../README.md#extrapolating-benchmark-results-from-several-nodes-to-many).


If you do not have access to a pyxis SLURM environment, to run it on 4 nodes:

```bash
GPUS_PER_NODE=8
NNODES=4
MASTER_ADDR=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1)
MASTER_PORT=6000
python -u -m torch.distributed.run \
    --nproc_per_node $GPUS_PER_NODE \
    --nnodes $NNODES \
    --rdzv_endpoint $MASTER_ADDR:$MASTER_PORT \
    --rdzv_backend c10d \
    --max_restarts 0 \
    --role `hostname -s`: \
    --tee 3 \
    torch-dist-bench.py
```

Notes:
- adapt `MASTER_ADDR` to rank 0 hostname if it's not a SLURM environment where it's derived automatically.

Here is how to launch it in a SLURM env with 4 nodes:
```bash
salloc --partition=mypartition --nodes=4 --ntasks-per-node=1 --cpus-per-task=48 --gres=gpu:8 --time=1:00:00 bash
srun --cpus-per-task=$SLURM_CPUS_PER_TASK --gres=gpu:8 --nodes=4 --tasks-per-node=1 python -u -m torch.distributed.run --nproc_per_node=8 --nnodes 4 --rdzv_endpoint $(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1):6000 --rdzv_backend c10d torch-dist-bench.py
```

Notes:
- You are likely to need to adapt `--cpus-per-task` and `--partition` arguments there.
- You do `salloc` once and then can repeat `srun` multiple times on the same allocation.

<a id="how-the-calls-are-timed"></a>

#### How the bandwidth is measured

By default each trial keeps the GPU busy for ~2ms, queues up to 10 back-to-back `dist.all_reduce` calls behind that, and divides the elapsed time by the number of calls. Payloads up to 64MiB get 10 calls, larger ones fewer, and those from 1GiB up a single call, where one call takes milliseconds anyway. This hides PyTorch's 20-30µs of host overhead per call, as it is hidden in a program whose host stays ahead of the GPU, e.g. a training loop with enough compute queued between its collectives - where the host doesn't stay ahead, such as with small collectives issued back to back or a program waiting on each result, use `--with-host-overhead`. The multiple calls also average out the ranks reaching the first one at slightly different times.

These bandwidth trials record a CUDA event only before the first call and after the last. The [latency](#latency) is measured by separate trials with an event after every call, because an event recorded between two queued calls slows them down: on an 8x B200 node a 1MiB all-reduce takes 35µs with one and 30µs without, and `nccl-tests` shows the same difference between its `-I 1` and its default timing. Timing the bandwidth with the per-call events would cost an all-reduce 9-13% of its bandwidth from 8KiB to 2MiB there, and the [other collectives](#other-collectives) up to 35%.

Here are the measurements on the same 8x H200 node as the plot in [torch-dist-bench](#torch-dist-bench), next to [nccl-tests](#nccl-tests)' run built against the same NCCL version - which is what code calling the NCCL API directly gets - sorted by payload, ascending:

| payload | default    | nccl-tests | difference |
| ------: | ---------: | ---------: | ---------: |
|   32KiB |   3.15GBps |   3.20GBps |        +2% |
|   64KiB |   6.16GBps |   6.26GBps |        +2% |
|  128KiB |  12.46GBps |  12.40GBps |      -0.5% |
|  256KiB |  24.68GBps |  24.63GBps |      -0.2% |
|  512KiB |  48.15GBps |  48.30GBps |      +0.3% |
|    1MiB |  74.57GBps |  72.45GBps |        -3% |
|    2MiB |  96.26GBps |  91.48GBps |        -5% |
|    4MiB | 145.14GBps | 139.97GBps |        -4% |
|    8MiB | 196.56GBps | 182.03GBps |        -7% |
|   16MiB | 255.90GBps | 242.45GBps |        -5% |
|   32MiB | 301.25GBps | 298.44GBps |      -0.9% |
|   64MiB | 368.86GBps | 369.82GBps |      +0.3% |
|  128MiB | 414.54GBps | 411.21GBps |      -0.8% |
|  256MiB | 441.87GBps | 442.27GBps |      +0.1% |
|  512MiB | 456.23GBps | 455.82GBps |      -0.1% |
|    1GiB | 465.91GBps | 464.00GBps |      -0.4% |
|    2GiB | 471.06GBps | 468.31GBps |      -0.6% |
|    4GiB | 474.13GBps | 473.10GBps |      -0.2% |
|    8GiB | 478.24GBps | 475.16GBps |      -0.6% |
|   16GiB | 482.25GBps | 480.70GBps |      -0.3% |

The two agree within 2%, except from 1MiB to 16MiB, where `nccl-tests` reads 3-7% lower.

If your workload captures its all-reduce calls in a CUDA graph through PyTorch, expect lower `busbw` at small payloads than this benchmark's default timing reports. Replaying PyTorch-captured all-reduces on B200 left a gap of about 2.5µs between consecutive ones, which cost regular all-reduces up to 9% and [symmetric memory](#symmetric-memory) ones 12-26% at 2MiB and below, where a call takes only 10-35µs.

Add `--with-host-overhead` to time one call per trial on an idle GPU instead. It charges that host overhead to every call - what an all-reduce costs when the program waits for its result before doing anything else. Its latency then also includes the ranks reaching the call at different times, as the latency of OSU's `osu_allreduce` does.

Neither mode times a collective that runs concurrently with compute kernels, as it does in a training loop that overlaps them. The kernels compete for the Streaming Multiprocessors (SMs) and the memory bandwidth, so an overlapped collective can take longer than reported here if it can't access immediately all the SMs it needs; `nccl-tests` doesn't time that either. [comm-compute-overlap-bench](#comm-compute-overlap-bench) measures the collectives of a training step running next to its compute.

#### Latency

Next to the bandwidth, the benchmark reports how long a single call takes - the median, the 99th percentile (p99) and the mean - and plots the median and the p99 against the payload size. [Latency](../README.md#latency) explains why for small payloads this is the number that matters, and what it adds up to in inference and training.

Other collectives can take longer than all-reduce at the same payload - see [which collective to measure latency with](../README.md#which-collective-to-measure-latency-with) - so time the ones your workload uses with `--collectives`.

![all-reduce-bench latency 8x H200](images/all-reduce-bench-latency-8xh200.png)

#### How the latency is measured

- Each call's time is the time from the end of the previous queued call to its own end, as in `nccl-tests`' per-iteration timing (`-I 1`), which it reports in its `i_*` columns, and as the median in its `-J` JSON output. The first call of a trial is left out, and a 1-element all-reduce after the busy wait lines the ranks up on the GPU before it: otherwise a rank whose busy wait ends first spends the difference waiting in its first calls - in one call for most collectives, but in up to ranks-1 calls for `batch_isend_irecv`, whose ring passes the wait on one rank per call.
- A call isn't done until it's done on every rank, so each call's time is that of its slowest rank, as in `nccl-tests`' per-iteration median and p99. Its `time` column is instead each rank's time per call averaged over the ranks, which is close for an all-reduce, whose ranks finish together, but lower for collectives whose ranks don't, such as `broadcast`.
- Small payloads get up to 1000 calls each, so that the p99 is the 10th slowest of them, and larger payloads fewer, once 1000 calls would move more than 40MiB - [Intel MPI Benchmarks](https://github.com/intel/mpi-benchmarks) counts its repetitions the same way. `nccl-tests` times 20 calls by default and OSU's `osu_allreduce` 1000 up to 8KiB and 100 above.
- Median and p99 rather than the mean, because one slow call moves the mean but not the median, and the p99 shows how slow the slow calls get. The mean is printed too.
- A rank's Python thread occasionally pauses for a few milliseconds. When that happens while it queues a trial's calls, its GPU runs out of queued work before the 2ms busy wait is over, and the trial times the pause rather than the all-reduce. Such trials are left out on all ranks, and the report says how many: on the 8x H200 node it was 50-60 of 1904 trials per run. Without this, the p99 at small payloads read anywhere from 19µs to 380µs and changed from run to run.

On the same 8x H200 node (`torch=2.14.0+cu130`, `nccl=2.30.7`), compared with `nccl-tests` timing 1000 calls per payload one by one (`-n 1000 -w 200 -I 1`, in-place), sorted by payload, ascending:

| payload | median | p99    | sym-mem<br>median | sym-mem<br>p99 | host<br>overhead<br>median | host<br>overhead<br>p99 | nccl-tests<br>`time` | nccl-tests<br>p99 |
| ------: | -----: | -----: | ----------------: | -------------: | -------------------------: | ----------------------: | -------------------: | ----------------: |
|      8B | 15.2µs | 16.1µs |             8.1µs |          9.0µs |                     36.6µs |                  3668µs |               14.9µs |            16.1µs |
|     64B | 17.9µs | 19.0µs |             8.1µs |          9.2µs |                     38.0µs |                  5166µs |               17.0µs |            19.0µs |
|    1KiB | 18.8µs | 19.8µs |             8.4µs |          9.3µs |                     39.1µs |                  5213µs |               18.2µs |            19.7µs |
|   32KiB | 20.9µs | 21.7µs |            11.6µs |         12.4µs |                     41.7µs |                  4877µs |               20.4µs |            21.6µs |
|  256KiB | 21.4µs | 21.9µs |            12.6µs |         13.8µs |                     43.5µs |                  3607µs |               21.0µs |            21.7µs |
|    1MiB | 27.7µs | 28.5µs |            16.3µs |         17.2µs |                     50.9µs |                    75µs |               27.8µs |            28.6µs |

sym-mem: run with `--sym-mem`; host overhead: run with `--with-host-overhead`.

The default timing agrees with `nccl-tests` within 1µs at the p99, and on an 8x B200 node with the same software the two agreed within 1µs as well - [Symmetric memory](../README.md#symmetric-memory) discusses the `--sym-mem` columns. `--with-host-overhead` keeps the trials in which a host paused, as that's what a program that waits on each all-reduce gets: its median adds the ~20µs of PyTorch's per-call overhead, and its p99 up to 256KiB is 3.6-5.2ms, because more than 1 call in 100 waited for some rank's paused host.

The report also names the smallest payload that reaches half the peak `busbw` - 16MiB or 32MiB on the 8x H200 node above, as 16MiB sits right at the half. Payloads below it get less than half the bandwidth the setup can give, and are better judged by their latency.

By default the latency is measured from 8B to 16GiB and the bandwidth from 32KiB to 16GiB, since below 32KiB a call's time is nearly all latency, so its `busbw` says little. `--min-payload` moves where the latency range starts, `--min-busbw-payload` where the bandwidth range starts, and `--max-payload` where both end - e.g. `--max-payload 16K` for a quick latency-only run.

#### Other collectives

The benchmark times `all_reduce` by default. To time other collectives, add `--collectives` with one or more of their names, comma separated, e.g. `--collectives all_gather,reduce_scatter` or `all` for all nine of them - `all_reduce`, `all_gather`, `reduce_scatter`, `all_to_all`, `broadcast`, `reduce`, `gather`, `scatter` and `batch_isend_irecv`. Examples:

```bash
python -u -m torch.distributed.run --nproc_per_node=8 torch-dist-bench.py --collectives all_gather,reduce_scatter
python -u -m torch.distributed.run --nproc_per_node=8 torch-dist-bench.py --collectives all
```

Each collective gets the same timing and plots as `all_reduce`, saved as `busbw-mean-<collective>-<host>-<ranks>.png` and `latency-<collective>-<host>-<ranks>.png`. When more than one is benchmarked, a `busbw` table and a latency-median table follow, payloads down the rows and collectives across - add `--separate-tables` for a table each with `algbw` and the latency's p99 and mean as well - and a summary table and two plots comparing them follow, saved as `busbw-mean-collectives-<host>-<ranks>.png` and `latency-collectives-<host>-<ranks>.png`. All nine from 8B to 16GiB take under 2 minutes on one 8x B200 node.

The payload, `algbw` and `busbw` follow `nccl-tests`, whose [PERFORMANCE.md](https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md) explains them. The payload is the larger of a rank's input and output buffers, and `busbw` is `algbw` multiplied by a factor that makes it comparable across collectives and numbers of ranks `n`:

| collective          | a rank's input            | a rank's output                 | `busbw`<br>factor |
| :------------------ | :------------------------ | :------------------------------ | :---------------- |
| `all_reduce`        | the payload               | the payload                     | 2(n-1)/n          |
| `all_gather`        | 1/n of the payload        | the payload                     | (n-1)/n           |
| `reduce_scatter`    | the payload               | 1/n of the payload              | (n-1)/n           |
| `all_to_all`        | the payload, 1/n per rank | the payload, 1/n from each rank | (n-1)/n           |
| `broadcast`         | the payload, on the root  | the payload                     | 1                 |
| `reduce`            | the payload               | the payload, on the root        | 1                 |
| `gather`            | 1/n of the payload        | the payload, on the root        | (n-1)/n           |
| `scatter`           | the payload, on the root  | 1/n of the payload              | (n-1)/n           |
| `batch_isend_irecv` | the payload, to rank+1    | the payload, from rank-1        | 1                 |

The root is rank 0, and `batch_isend_irecv` has each rank send to the next rank and receive from the previous one, as `nccl-tests` does. The send and the receive are issued together as one batch: unbatched, they'd run one after the other on the same stream, and each rank's send would wait on its neighbour's receive, which is queued behind that neighbour's own send.

As in `nccl-tests`, the 1/n pieces are rounded down to a multiple of 16 bytes, so payloads with less than 16 bytes per rank are skipped - those below 128B on 8 ranks - and with a number of ranks that isn't a power of 2, `all_gather`, `gather`, `reduce_scatter`, `scatter` and `all_to_all` move a little less than the payload, and the table reports what they did move.

Here are all nine on an 8x B200 node (`torch=2.14.1+cu130`, `nccl=2.30.7`, 2 minutes for the whole sweep), as the benchmark prints them - the `busbw` and the latency median of each collective at every payload, then the summary:

```
The average bandwidth and the per-call latency of 9 collectives over 8 ranks (at least 5 warmups / 20 trials, up to 10 queued calls per trial):

busbw, GBps
|  pay   |  all_  |  all_  | reduce_ | all_to | broad  | reduce | gather | scatter | batch  |
|  load  | reduce | gather | scatter |  _all  |  cast  |        |        |         | _isend |
|        |        |        |         |        |        |        |        |         | _irecv |
| -----: | -----: | -----: | ------: | -----: | -----: | -----: | -----: | ------: | -----: |
|  32KiB |   2.17 |   1.64 |    1.70 |   2.45 |   2.78 |   2.97 |   3.68 |    2.67 |   2.34 |
|  64KiB |   4.18 |   3.12 |    3.22 |   4.59 |   5.28 |   5.24 |   6.84 |    4.97 |   4.22 |
| 128KiB |   8.13 |   6.12 |    6.29 |   8.33 |  10.40 |  10.40 |  13.04 |    9.92 |   7.69 |
| 256KiB |  15.91 |  11.90 |   12.31 |  13.11 |  19.00 |  20.45 |  20.78 |   14.58 |  15.11 |
| 512KiB |  29.50 |  21.65 |   22.25 |  23.85 |  36.08 |  36.36 |  37.16 |   27.18 |  25.00 |
|   1MiB |  58.93 |  43.53 |   44.73 |  42.67 |  71.98 |  72.89 |  65.03 |   48.68 |  38.80 |
|   2MiB | 106.27 |  76.21 |   80.68 |  82.44 | 108.21 | 112.18 | 129.13 |   92.42 |  54.07 |
|   4MiB | 131.71 | 116.90 |  126.13 | 137.51 | 143.11 | 151.16 | 232.74 |  164.62 |  69.05 |
|   8MiB | 201.12 | 156.61 |  169.33 | 209.13 | 225.24 | 237.76 | 354.29 |  259.37 |  77.06 |
|  16MiB | 296.16 | 294.05 |  285.91 | 284.06 | 315.35 | 329.76 | 469.87 |  372.69 |  81.14 |
|  32MiB | 364.90 | 252.67 |  264.12 | 360.63 | 385.89 | 402.28 | 556.43 |  494.93 |  83.57 |
|  64MiB | 421.74 | 418.71 |  419.83 | 434.48 | 474.91 | 486.08 | 630.14 |  572.21 |  84.83 |
| 128MiB | 591.12 | 556.63 |  560.30 | 491.21 | 537.97 | 550.18 | 668.70 |  595.42 | 167.76 |
| 256MiB | 659.60 | 582.00 |  591.78 | 531.85 | 557.36 | 570.34 | 692.03 |  632.65 | 332.74 |
| 512MiB | 703.05 | 597.64 |  612.24 | 555.99 | 561.76 | 582.73 | 702.41 |  667.78 | 624.07 |
|   1GiB | 726.53 | 609.48 |  624.93 | 606.00 | 560.04 | 589.18 | 763.36 |  706.41 | 640.10 |
|   2GiB | 741.30 | 629.10 |  656.15 | 608.20 | 602.80 | 638.31 | 711.24 |  700.79 | 649.89 |
|   4GiB | 749.77 | 644.07 |  676.61 | 645.36 | 637.73 | 667.94 | 713.73 |  712.37 | 654.43 |
|   8GiB | 833.39 | 655.67 |  685.19 | 654.13 | 664.05 | 686.42 | 716.57 |  715.36 | 657.03 |
|  16GiB | 840.18 | 661.74 |  689.72 | 658.62 | 674.19 | 688.60 | 718.37 |  717.23 | 658.47 |

latency median, us
|  pay   |   all_  |   all_  | reduce_ |  all_to |  broad  |  reduce |  gather | scatter |  batch  |
|  load  |  reduce |  gather | scatter |   _all  |   cast  |         |         |         |  _isend |
|        |         |         |         |         |         |         |         |         |  _irecv |
| -----: | ------: | ------: | ------: | ------: | ------: | ------: | ------: | ------: | ------: |
|     8B |    23.6 |         |         |         |    12.3 |    11.6 |         |         |    16.4 |
|    16B |    23.5 |         |         |         |    12.3 |    11.6 |         |         |    16.4 |
|    32B |    23.6 |         |         |         |    12.3 |    11.6 |         |         |    16.4 |
|    64B |    27.6 |         |         |         |    12.3 |    11.6 |         |         |    16.5 |
|   128B |    28.7 |    19.8 |    19.7 |    16.4 |    12.3 |    11.6 |    12.3 |    15.4 |    16.4 |
|   256B |    28.7 |    20.4 |    19.8 |    16.4 |    12.3 |    11.6 |    12.2 |    15.4 |    16.4 |
|   512B |    28.7 |    20.5 |    20.4 |    16.4 |    12.3 |    11.6 |    12.3 |    15.4 |    16.4 |
|   1KiB |    29.7 |    20.5 |    20.5 |    16.4 |    12.3 |    12.3 |    12.3 |    15.4 |    16.5 |
|   2KiB |    29.9 |    20.5 |    20.5 |    16.4 |    12.4 |    12.3 |    12.3 |    15.4 |    17.5 |
|   4KiB |    30.0 |    20.5 |    20.5 |    16.4 |    14.3 |    14.3 |    12.3 |    15.4 |    18.4 |
|   8KiB |    30.7 |    20.6 |    20.5 |    16.4 |    14.4 |    15.4 |    12.3 |    15.4 |    19.5 |
|  16KiB |    30.7 |    21.5 |    20.6 |    16.4 |    14.4 |    15.4 |    12.3 |    15.4 |    20.5 |
|  32KiB |    30.8 |    21.8 |    21.5 |    17.4 |    16.4 |    15.5 |    12.3 |    15.4 |    23.6 |
|  64KiB |    31.8 |    22.6 |    22.5 |    17.5 |    16.5 |    16.5 |    12.3 |    16.4 |    24.7 |
| 128KiB |    32.8 |    23.6 |    22.6 |    19.4 |    17.4 |    16.5 |    13.5 |    16.4 |    26.6 |
| 256KiB |    34.0 |    24.6 |    23.8 |    22.7 |    19.4 |    18.4 |    15.5 |    20.7 |    28.7 |
| 512KiB |    36.4 |    26.6 |    25.6 |    24.6 |    19.5 |    18.6 |    16.4 |    21.5 |    31.7 |
|   1MiB |    36.8 |    26.6 |    25.7 |    26.7 |    19.6 |    19.3 |    18.4 |    24.5 |    38.9 |
|   2MiB |    38.9 |    28.7 |    27.6 |    27.9 |    24.7 |    23.7 |    18.4 |    24.7 |    51.2 |
|   4MiB |    60.4 |    36.8 |    33.9 |    32.8 |    32.8 |    30.9 |    20.5 |    27.7 |    71.7 |
|   8MiB |    77.8 |    51.3 |    48.2 |    41.0 |    38.1 |    36.8 |    24.7 |    33.9 |   122.8 |
|  16MiB |   103.8 |    55.3 |    56.3 |    57.3 |    51.1 |    49.0 |    35.6 |    44.0 |   229.4 |
|  32MiB |   166.0 |   122.9 |   118.1 |    88.1 |    78.8 |    75.9 |    57.3 |    64.5 |   438.4 |
|  64MiB |   284.7 |   145.4 |   144.4 |   142.4 |   131.1 |   133.1 |    98.3 |   109.6 |   833.8 |
| 128MiB |   402.8 |   216.1 |   215.1 |   248.9 |   233.5 |   235.6 |   179.3 |   204.8 |   838.9 |
| 256MiB |   718.9 |   408.6 |   404.5 |   451.6 |   441.4 |   446.3 |   341.6 |   390.1 |   839.4 |
| 512MiB |  1345.5 |   795.5 |   775.2 |   859.1 |   860.9 |   845.6 |   671.1 |   754.7 |   880.6 |
|   1GiB |  2595.8 |  1549.3 |  1518.6 |  1555.9 |  2128.8 |  2016.3 |  1415.2 |  1353.7 |  1694.2 |
|   2GiB |  5081.1 |  2999.3 |  2879.5 |  3098.6 |  3775.5 |  3555.3 |  2725.9 |  2750.5 |  3325.9 |
|   4GiB | 10052.6 |  5853.7 |  5572.6 |  5836.8 |  6942.7 |  6619.1 |  5432.3 |  5336.1 |  6597.6 |
|   8GiB | 18091.5 | 11482.1 | 11005.9 | 11518.0 | 13140.5 | 12708.4 | 10652.7 | 10623.0 | 13150.2 |
|  16GiB | 35853.3 | 22769.6 | 21846.0 | 22860.8 | 25700.9 | 25147.9 | 21085.1 | 21192.7 | 26211.3 |
```

```
Summary of 9 collectives over 8 ranks:

fastest median latency
|     collective    | payload | fastest |
| :---------------- | ------: | ------: |
| reduce            |      8B |  11.6us |
| gather            |    256B |  12.2us |
| broadcast         |      8B |  12.3us |
| scatter           |    128B |  15.4us |
| all_to_all        |    128B |  16.4us |
| batch_isend_irecv |      8B |  16.4us |
| reduce_scatter    |    128B |  19.7us |
| all_gather        |    128B |  19.8us |
| all_reduce        |     16B |  23.5us |

busbw
|     collective    | payload |    peak    | half-peak |
|                   |         |            |  payload  |
| :---------------- | ------: | ---------: | --------: |
| all_reduce        |   16GiB | 840.18GBps |     64MiB |
| gather            |    1GiB | 763.36GBps |     16MiB |
| scatter           |   16GiB | 717.23GBps |     16MiB |
| reduce_scatter    |   16GiB | 689.72GBps |     64MiB |
| reduce            |   16GiB | 688.60GBps |     32MiB |
| broadcast         |   16GiB | 674.19GBps |     32MiB |
| all_gather        |   16GiB | 661.74GBps |     64MiB |
| all_to_all        |   16GiB | 658.62GBps |     32MiB |
| batch_isend_irecv |   16GiB | 658.47GBps |    256MiB |
```

The fastest median is the smallest latency median across the measured payloads. The half-peak payload is the smallest payload reaching half the collective's peak `busbw`, as in [How the latency is measured](#how-the-latency-is-measured).

![torch-dist-bench bus bandwidth 8x B200](images/torch-dist-bench-busbw-8xb200.png)

![torch-dist-bench latency 8x B200](images/torch-dist-bench-latency-8xb200.png)

Here is the summary of a separate run with `--sym-mem`, on the same node with the same software:

```
Summary of 9 collectives over 8 ranks:

fastest median latency
|     collective    | payload | fastest |
| :---------------- | ------: | ------: |
| reduce            |      8B |  11.4us |
| broadcast         |      8B |  11.5us |
| all_gather        |    128B |  11.6us |
| all_reduce        |      8B |  11.6us |
| reduce_scatter    |    128B |  11.6us |
| gather            |    128B |  12.0us |
| scatter           |    4KiB |  14.5us |
| all_to_all        |    256B |  15.8us |
| batch_isend_irecv |    512B |  18.2us |

busbw
|     collective    | payload |    peak    | half-peak |
|                   |         |            |  payload  |
| :---------------- | ------: | ---------: | --------: |
| all_reduce        |   16GiB | 821.32GBps |      8MiB |
| gather            |    1GiB | 764.43GBps |     16MiB |
| all_gather        |   16GiB | 749.03GBps |     16MiB |
| scatter           |   16GiB | 723.31GBps |     16MiB |
| broadcast         |   16GiB | 699.76GBps |    128MiB |
| batch_isend_irecv |   16GiB | 691.05GBps |    256MiB |
| all_to_all        |   16GiB | 690.76GBps |     32MiB |
| reduce            |   16GiB | 689.41GBps |     32MiB |
| reduce_scatter    |    8GiB | 489.13GBps |      8MiB |
```

[Collectives other than all-reduce](../README.md#collectives-other-than-all-reduce) discusses what these numbers show.

Against `nccl-tests` built with NCCL 2.30.7 on an 8x B200 node - its per-iteration median and p99 (`-I 1`) for the latency, its default timing for the bandwidth - `all_reduce`, `all_gather`, `reduce_scatter`, `all_to_all`, `broadcast`, `reduce` and `gather` agree within about 1µs up to 1MiB and within 2% at 16GiB, and so do their p99s. Where they differ, it's because PyTorch runs the collective differently or `nccl-tests` times it differently:

- `scatter` takes 3-4µs more up to 128KiB and 6-7µs more from 256KiB to 1MiB, and gets 7-24% less `busbw` from 8KiB to 256MiB. `torch.distributed.scatter` sends each rank its piece with separate NCCL sends, while `nccl-tests` calls NCCL's own `ncclScatter`, added in NCCL 2.28. For `gather` the benchmark calls `torch.distributed.gather_single`, which uses `ncclGather` when PyTorch was built with NCCL>=2.28.3, and agrees with `nccl-tests`. The older `torch.distributed.gather`, which takes a list of output tensors and uses separate sends and receives, took 3.7µs longer at 1KiB.
- `batch_isend_irecv` takes 2-4µs more up to 128KiB. Its send to the next rank and receive from the previous one go through PyTorch's point-to-point path rather than a single collective call. Its `busbw` agrees within 9% from 8KiB up, and within 1% from 32MiB up.
- `broadcast` and `reduce` get 7-15% less `busbw` from 4MiB to 2GiB, because back-to-back `broadcast`s and `reduce`s overlap, unlike `all_reduce`s, and `nccl-tests` times 20 calls in a row, while this benchmark times trials of at most 10 calls, and of 1 call from 1GiB. Against a single `nccl-tests` call (`-n 1`) its 1GiB `broadcast`, at 1.89ms, is within 5%. Its latency median at 1GiB is 2.09ms, because a call's latency is the slowest rank's while the bandwidth, like `nccl-tests`' `time` column, averages over the ranks, and a `broadcast`'s ranks don't finish together.

#### Other implementations

Other benchmarks that measure the latency of collectives, with the payload range each one sweeps by default:

- [nccl-tests](https://github.com/NVIDIA/nccl-tests) - NVIDIA's benchmark of every NCCL collective through the NCCL C API; `time` is the mean per call, `-I 1` adds per-call min, max and p99. One 32MiB payload by default, while its README sweeps `-b 8 -e 128M` on one node and `-b 8 -e 8G` on 8 nodes - see [nccl-tests](#nccl-tests).
- [rccl-tests](https://github.com/ROCm/rccl-tests) - the same benchmark for AMD's RCCL, with the same flags and columns.
- [OSU Micro-Benchmarks](https://mvapich.cse.ohio-state.edu/benchmarks/) - the MPI benchmarks from the MVAPICH team; `osu_allreduce` and its siblings report the average, min and max latency per call, 1B to 1MiB by default.
- [Intel MPI Benchmarks](https://github.com/intel/mpi-benchmarks) - `IMB-MPI1 Allreduce` and the other collectives report `t_min`, `t_max` and `t_avg` per call, 0B to 4MiB by default.
- [PARAM](https://github.com/facebookresearch/param) - Meta's benchmarks, whose `train/comms/pt/comms.py` times collectives through `torch.distributed` like this benchmark does and reports p50, p75 and p95 latency, 8B to 64B by default.
- [UCC perftest](https://github.com/openucx/ucc) - `ucc_perftest` times collectives through UCC, which can run over NCCL, and reports the average, min and max latency; one 128-element payload by default.
- [MSCCL++](https://github.com/microsoft/mscclpp) - its `python/mscclpp_benchmark/allreduce_bench.py` times MSCCL++'s all-reduce kernels against NCCL's from 4KiB to 1GiB. See [Other collective libraries](../README.md#other-collective-libraries).
- [DeepEP](https://github.com/deepseek-ai/DeepEP) - DeepSeek's MoE expert-parallel all-to-all library, whose tests time its dispatch and combine kernels at realistic token counts rather than sweeping payload sizes. See [Other collective libraries](../README.md#other-collective-libraries).

The [EAI cookbook](https://github.com/EleutherAI/cookbook) contains a set of [communication benchmarks](https://github.com/EleutherAI/cookbook/tree/main/benchmarks/communication) for each collective that you can use to quickly measure the throughput of your internode or intranode network.


#### Symmetric memory

Symmetric memory can speed up NCCL comms significantly at lower payloads. See [Symmetric memory](../README.md#symmetric-memory) for details.

To run the collectives on buffers registered as an NCCL symmetric memory window, add `--sym-mem` (similar to `nccl-tests -R 2`), which lets NCCL>=2.27 use its symmetric kernels for the collectives that have them. The benchmark refuses `--sym-mem` below torch 2.12 and NCCL 2.29, since every earlier release tested hangs in `broadcast` with it. Run the benchmark with and without it to see what symmetric memory gains on your setup. [Collectives other than all-reduce](../README.md#collectives-other-than-all-reduce) shows which collectives it speeds up on a B200 node, and which it slows down.

#### CTA policy

NCCL>=2.28 can change how many Cooperative Thread Arrays (CTAs), blocks of threads that each run on one SM, NCCL picks for each collective, with a communicator's CTA policy: `default`, `efficiency` or `zero` - see [CTA policy](../README.md#cta-policy) for what each one does, and [Trading collective speed for compute](../exposed-communication.md#trading-collective-speed-for-compute-cta-policy) for what it cost the collectives and the compute running alongside them on an 8x B300 node. This benchmark sets the policy of its process group with `--cta-policy`, and exits if the torch or the NCCL it runs with doesn't have it. `zero` runs `all_gather` and `all_to_all` on the copy engines only on symmetric memory, so add `--sym-mem` with it.

Add `--cta-policy efficiency` or `--cta-policy zero` to see what the policy costs the collectives themselves:

```
python -u -m torch.distributed.run --nproc_per_node 8 --rdzv_endpoint localhost:6000 --rdzv_backend c10d \
    torch-dist-bench.py --collectives all_gather,all_to_all --sym-mem --cta-policy zero
```


### comm-compute-overlap-bench

[comm-compute-overlap-bench.py](comm-compute-overlap-bench.py) - a tool to measure how much of a training step's communication overlaps with its compute. Through the forward phase of its tensor, sequence, context and expert parallelism patterns, it also measures how much of an inference prefill's communication does. It runs the collectives of a data-parallel framework or of tensor, sequence, context, expert or pipeline parallelism on their own CUDA streams next to the compute of a stack of transformer layers, in the order and with the stream dependencies that framework or scheme uses, and times the step 3 ways: the compute alone, the communication alone, and both together.

How much longer the step takes with both than with the compute alone is the exposed communication: the communication that didn't overlap with the compute, plus how much the two slowed each other down. Use the tool to see how much a framework's settings, e.g. its bucket sizes, change the exposed communication on your hardware, without setting up the framework and a model.

Decode, the phase after the prefill that generates one token of each sequence at a time, communicates too, e.g. tensor parallelism all-reduces each layer's output for every token it generates. The patterns don't model it: their attention covers only the step's own tokens, while each decode step's attention also reads the [KV cache](../../inference/README.md#kv-caching) of all the earlier tokens of each sequence. With as few tokens (`--tokens`) as a decode step's batch, the forward phase has a decode step's matmul shapes and collective payloads, but not its attention.

[Exposed Communication by Parallelism Pattern](../exposed-communication.md) describes the patterns, and which framework's code each one copies. Each has settings that `--list-patterns` lists and `--set` changes.

#### Running it

`--set` changes a pattern's settings. Where a setting matches one of the framework's arguments or config keys it has the same name, so that DeepSpeed's are given in elements and DDP's in MiB. The degrees of the tensor, sequence, context and expert parallelism patterns, e.g. `--set tp=4`, split the GPUs into groups of that many consecutive ranks, and default to the GPUs of a node. The compute is a stack of transformer layers, each with the q, k, v, o, gate, up and down projections and causal attention in bf16, a weightless RMSNorm before attention and before the MLP, and with `ep` an MoE layer's experts in place of gate, up and down. The layers' shape comes from `--model`, as a preset, a local `config.json` or a Hugging Face Hub model name. For example, for 32 layers of Llama-3.1-8B with DeepSpeed ZeRO-2 and its `overlap_comm` turned on:

```
python -u -m torch.distributed.run --nproc_per_node 8 --rdzv_endpoint localhost:6000 --rdzv_backend c10d \
    comm-compute-overlap-bench.py --pattern ds-zero2 --model llama-3.1-8b --layers 32 --tokens 8192 \
    --set overlap_comm=1
```

`--list-patterns` runs without a distributed launcher:

```
python comm-compute-overlap-bench.py --list-patterns
```

#### Single-node examples

More single-node examples, each on 8 GPUs. FSDP2 with Llama-3.1-8B's layers and 8Ki tokens per rank:

```
python -u -m torch.distributed.run --nproc_per_node 8 --rdzv_endpoint localhost:6000 --rdzv_backend c10d \
    comm-compute-overlap-bench.py --pattern fsdp --model llama-3.1-8b --tokens 8192
```

DeepSpeed ZeRO-2 with your own model's layers at 2 token counts, which `--tokens` takes comma-separated, with `overlap_comm` on and the gradients reduced in fp32:

```
python -u -m torch.distributed.run --nproc_per_node 8 --rdzv_endpoint localhost:6000 --rdzv_backend c10d \
    comm-compute-overlap-bench.py --pattern ds-zero2 --model path/to/config.json --tokens 4096,16384 \
    --set overlap_comm=1,communication_data_type=fp32
```

Megatron-LM tensor parallelism with sequence parallelism over 8 GPUs, with 16Ki tokens per tensor-parallel group:

```
python -u -m torch.distributed.run --nproc_per_node 8 --rdzv_endpoint localhost:6000 --rdzv_backend c10d \
    comm-compute-overlap-bench.py --pattern sp-megatron --set tp=8 --tokens 16384
```

Expert parallelism with 32 layers of Qwen3-30B-A3B in 2 micro-batches, with [DeepEP](https://github.com/deepseek-ai/DeepEP)'s dispatch and combine in place of the all-to-alls, which needs DeepEP installed, and PyTorch to load the NCCL library that DeepEP was built with:

```
python -u -m torch.distributed.run --nproc_per_node 8 --rdzv_endpoint localhost:6000 --rdzv_backend c10d \
    comm-compute-overlap-bench.py --pattern ep --model qwen3-30b-a3b --layers 32 --tokens 8192 \
    --seqlen 4096 --set dispatcher=deepep,micro_batches=2
```

Megatron-LM's interleaved pipeline schedule over 8 GPUs, with 2 chunks of layers on each and 16 micro-batches of 4Ki tokens:

```
python -u -m torch.distributed.run --nproc_per_node 8 --rdzv_endpoint localhost:6000 --rdzv_backend c10d \
    comm-compute-overlap-bench.py --pattern pp --model llama-3.1-8b --layers 32 --tokens 4096 \
    --set virtual_stages=2,micro_batches=16
```

`all_gather` alone and queued before a bf16 8192x8192x8192 matmul, over payloads from 1MiB to 1GiB:

```
python -u -m torch.distributed.run --nproc_per_node 8 --rdzv_endpoint localhost:6000 --rdzv_backend c10d \
    comm-compute-overlap-bench.py --pattern contention \
    --set collective=all_gather,kernel=matmul:8192x8192x8192,min_payload=1M,max_payload=1G
```

#### Multi-node with SLURM

The FSDP2 example on 4 nodes of 8 GPUs with SLURM. Get an allocation with `salloc`, as in the first line, or put the `srun` line in an `sbatch` script - `srun` starts the launcher on each node, and the rendezvous endpoint is the allocation's first node:

```
salloc --partition=mypartition --nodes=4 --ntasks-per-node=1 --cpus-per-task=48 --gres=gpu:8 --time=1:00:00 bash

srun --gres=gpu:8 --nodes=4 --tasks-per-node=1 \
    python -u -m torch.distributed.run --nproc_per_node 8 --nnodes 4 \
    --rdzv_endpoint $(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1):6000 --rdzv_backend c10d \
    comm-compute-overlap-bench.py --pattern fsdp --model llama-3.1-8b --tokens 8192
```

#### Multi-node with pdsh

The FSDP2 example on 4 nodes of 8 GPUs with `pdsh`, which needs passwordless ssh between the nodes. Either hardcode the IPs or hostnames:

```
MASTER_HOST=10.0.0.10
HOSTS=10.0.0.10,10.0.0.11,10.0.0.12,10.0.0.13
NNODES=4
```

or, if you already have a DeepSpeed-style hostfile, with a `hostname slots=x` entry per line, or an MPI-style one, with a `hostname` per line, take them from it:

```
MASTER_HOST=$(cat ~/hostfile | cut -d " " -f1 | head -1)
HOSTS=$(cat ~/hostfile | cut -d " " -f1 | tr '\n' ',' | sed 's/,*$//g')
NNODES=4
```

You can first check that your `pdsh` setup works with this quick command, which prints the hostname of each participating node:

```
PDSH_RCMD_TYPE=ssh pdsh -w $HOSTS hostname
```

Then run the benchmark, after setting `DIR` to the directory that holds the script - `pdsh` doesn't run the command in your current working directory, so the script has to be given by its full path:

```
DIR=/change/the/path/benchmarks
PDSH_RCMD_TYPE=ssh pdsh -w $HOSTS \
    python -u -m torch.distributed.run --nproc_per_node 8 --nnodes $NNODES \
    --rdzv_endpoint $MASTER_HOST:6000 --rdzv_backend c10d \
    $DIR/comm-compute-overlap-bench.py --pattern fsdp --model llama-3.1-8b --tokens 8192
```

#### Multi-node by hand

You can also launch the same command on all participating nodes manually. The `c10d` rendezvous assigns the node ranks, so the command is the same on each node, as long as `MASTER_HOST` is the first node on all of them, taken from a hostfile present on every node or set by hand:

```
MASTER_HOST=$(cat ~/hostfile | cut -d " " -f1 | head -1)
NNODES=4
python -u -m torch.distributed.run --nproc_per_node 8 --nnodes $NNODES --rdzv_endpoint $MASTER_HOST:6000 \
    --rdzv_backend c10d comm-compute-overlap-bench.py --pattern fsdp --model llama-3.1-8b --tokens 8192
```

footnote: To measure the collectives alone, without the compute, use [torch-dist-bench](#torch-dist-bench).

#### Reading the results

The FSDP2 example with `--layers 32`, on an 8x B200 node (`torch=2.14.0+cu130`, `nccl=2.30.7`), gives:

8Ki tokens per rank, in sequences of 8Ki - forward: 32 all_gather calls of 416MiB, 13GiB in all; backward: 32 all_gather calls of 416MiB, 13GiB in all; backward: 32 reduce_scatter calls of 416MiB, 13GiB in all:

| phase    | compute<br>alone | comm<br>alone | overlapped | exposed<br>comm | compute<br>slowdown |
| :------- | ---------------: | ------------: | ---------: | --------------: | ------------------: |
| forward  |         116.51ms |       22.37ms |   128.30ms |   11.80ms (53%) |               10.1% |
| backward |         274.24ms |       44.61ms |   297.43ms |   23.19ms (52%) |                8.5% |
| step     |         390.15ms |       66.92ms |   424.31ms |   34.17ms (51%) |                8.8% |

The overlapped column is the step with both the compute and the communication. The exposed comm is how much longer the step takes with both than with the compute alone: the time the communication added to it, which up to all of the communication's time is the communication that didn't overlap with the compute, together with how much the two slowed each other down. It's given in ms and, in parentheses, as a percentage of the communication alone, the comm cost: 0% when all of the communication overlapped with the compute, 100% when all of it was exposed and the step took as long as its compute and its communication one after the other, and above 100% when the step took longer still, as when the ranks waited at each collective for the slowest one. The compute slowdown is the same time as a percentage of the compute alone.

#### How the step is measured

Before each trial the GPUs idle for 100ms. bf16 matmuls run a B200 at its power limit, and how fast they run there depends on what the GPU ran in the previous tens of ms: on an 8x B200 node, 20ms of 8192x8192x8192 matmuls took up to 17.5% longer right after other matmuls than after 100ms of idling; after that much idling, what had run before no longer mattered. Without the idle gap each trial starts from whatever the trial before it left behind: the `contention` pattern's matmuls alone, whose trials follow those of the collective alone, then took up to 6.6% longer at one payload than at another of the same run, with 20ms trials at both, against 0.1-0.2% with the gap.

The training-step patterns changed little with or without the idle gap: with 32 layers of Llama-3.1-8B, activation checkpointing and 32Ki and 64Ki tokens per rank, the gap changed the compute alone of `ddp`, `fsdp`, `ds-zero3` and `tp` by at most 0.45% per step, and their exposed communication by at most 18ms, in either direction. The same `ddp` run at 32Ki tokens exposed 77ms one day and 57ms another, so both changes are within how much a run varies from day to day.

The benchmark exits if a trial computes inf or NaN on any rank, in the step's output, its input gradient or a weight gradient: a matmul of inf and NaN draws less power than one of finite values, and so runs faster at the power cap, which makes the times invalid. The norms before attention and before the MLP keep the values finite, which without them grow with each layer until bf16 overflows.

In the compute alone of the tensor, sequence and context parallelism patterns, `comm-compute-overlap-bench.py` replaces the output of each collective call with a stand-in: the output that the same call produced in a step with the collectives, so that the compute alone and the overlapped step compute on identical matrices.

Keeping every output of a step takes memory: with `ep`, Qwen3-30B-A3B and 16Ki tokens per GPU on an 8x B200 node, 124GiB per GPU, against 28GiB without them. So in `ep` both the overlapped step and the compute alone use a stand-in for each all-to-all's output: the input of the same all-to-all one layer earlier, and for a step's first layer that of the last layer in the step before. The all-to-alls still run in the overlapped step, but their output goes unused. With the balanced routing each GPU sends a tensor of the same shape as the one it receives, with values drawn alike, so both steps compute the same work on identical matrices.

Both steps need the same stand-in, because the experts' forward matmuls run at the GPU's power limit, where their clock depends on the values they multiply. With the stand-in in the compute alone only, gpt-oss-20b's compute alone with 2 micro-batches came out 0.5% to 0.6% faster than with the stored outputs, against a run-to-run spread of 0.1% to 0.3%, and that difference went into the exposed communication. In an NVIDIA Nsight Compute profile those matmuls ran at 1456MHz on the stand-in against 1440MHz on the stored outputs, while the stand-in itself was read from memory: 1.6% of its reads hit the L2 cache. With the same stand-in in both steps, the exposed communication of each model came within the run-to-run spread of the stored outputs': for gpt-oss-20b with 2 micro-batches, 44.80ms against 45.00ms.

With [`cp-rsa`](../exposed-communication.md#other-parallelism-patterns), a context-parallel pattern based on ring attention, and 2Ki tokens per GPU on an 8x B200 node, turning off its CUDA graphs (`--set cuda_graphs=0`) made the host take longer to queue each ring step's attention kernels than the GPU took to run them. In an NVIDIA [Nsight Systems](../../debug/pytorch.md#nvidia-nsight-systems) (`nsys`) trace of the compute alone, the compute stream ran kernels for ~133-136ms of trials that took ~173-249ms, over the 8 GPUs and 2 trials, and every kernel that followed an idle gap started within 4µs of the end of the call that launched it. The tracing itself adds host time to each launch: untraced, the compute alone took ~204ms.

In the same job, queuing each ring step's attention as a CUDA graph brought the compute alone down to ~144ms, and its trace had the compute stream busy for ~134-138ms of ~141-145ms. At 4Ki tokens the graphs changed the compute alone by 0.2%, ~330ms against ~331ms.

When the GPU runs a step faster than the host can queue it, the compute alone measures the host: without the graphs, `cp-rsa` exposed 83% of its communication at 2Ki tokens, against 40% with them in that job.

nsys traces of the other patterns of [Other parallelism patterns](../exposed-communication.md#other-parallelism-patterns), each at its smallest token count, had the compute stream idle for 1.3-6.4% of the compute alone, except `ep` with Qwen3-30B-A3B and 2 microbatches at 4Ki tokens, at 11.9-22.7%. That wait came from the tracing: untraced, its compute alone took 94.47ms, against 88.79-89.53ms of kernels in the trace, about as far above its kernels as the other patterns' compute alone.

#### Drawing the figures

[comm-compute-overlap-plot.py](comm-compute-overlap-plot.py) draws the figures of [Exposed Communication by Parallelism Pattern](../exposed-communication.md), each run's step as a bar of its compute alone and its exposed communication. It doesn't read the benchmark's output: the numbers the benchmark printed for each run are typed into its `FIGURES` dictionary, so to redraw a figure after re-running a measurement, or to draw your own runs, edit the numbers there and run it again. It needs matplotlib.

#### Sources and further reading

The patterns follow DeepSpeed's, PyTorch's, Megatron-LM's and Transformer Engine's code as of 2026-10, which in places differs from the papers below, e.g. FSDP2 shards each parameter on its own, rather than the flat buffer of a layer's parameters that the FSDP paper describes.

For what the patterns measured on one and on 4 nodes, and the `contention` pattern under each CTA policy, see [Exposed Communication by Parallelism Pattern](../exposed-communication.md).

Further reading:

- [ZeRO: Memory Optimizations Toward Training Trillion Parameter Models](https://arxiv.org/abs/1910.02054) - the paper behind DeepSpeed's ZeRO stages.
- [PyTorch Distributed: Experiences on Accelerating Data Parallel Training](https://arxiv.org/abs/2006.15704) - DDP's gradient buckets and how they overlap with backward.
- [PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel](https://arxiv.org/abs/2304.11277) - FSDP's prefetching and its rate limiter.
- [T3: Transparent Tracking & Triggering for Fine-grained Overlap of Compute & Collectives](https://arxiv.org/abs/2401.16677) - overlapping the communication of tensor parallelism, which has to wait for the compute that produces it.
- [Reducing Activation Recomputation in Large Transformer Models](https://arxiv.org/abs/2205.05198) - Megatron-LM's sequence parallelism, which turns tensor parallelism's all-reduces into all-gathers and reduce-scatters.
- [DeepSpeed Ulysses: System Optimizations for Enabling Training of Extreme Long Sequence Transformer Models](https://arxiv.org/abs/2309.14509) - the all-to-alls between splitting the sequence and splitting the attention heads.
- [Sequence Parallelism: Long Sequence Training from System Perspective](https://arxiv.org/abs/2105.13120) - ring self-attention, which passes the keys and values around a ring of GPUs.
- [Ring Attention with Blockwise Transformers for Near-Infinite Context](https://arxiv.org/abs/2310.01889) - the blockwise ring attention that overlaps sending the keys and values with the attention compute.


### all_gather_object vs all_reduce

[all_gather_object_vs_all_reduce.py](all_gather_object_vs_all_reduce.py) - a quick benchmark showing 23x speed up when moving from `all_gather_object` to `all_reduce` when collecting completion status from the process group. e.g. when implementing some sort of all-processes-are-done flag. This technique is usually used for synchronizing GPUs when they may complete at different number of iterations - which one needs for inference over multiple DP channels, or when one wants to sync a `StopIteration` event in `DataLoader`. See also [all_gather_object_vs_all_gather.py](./all_gather_object_vs_all_gather.py).

### all_reduce latency comparison

[all_reduce_latency_comp.py](all_reduce_latency_comp.py) - exemplifies how 1x 4GB reduction is much faster than 1000x 4MB reductions.

### nccl-tests

[NVIDIA/nccl-tests](https://github.com/NVIDIA/nccl-tests) benchmarks collectives - `all-reduce`, `all-gather`, `reduce-scatter` and the rest - and reports the same `busbw`/`algbw` columns as [torch-dist-bench.py](torch-dist-bench.py).

Which of the two to use depends on what you're writing. If it's a PyTorch program, use `torch-dist-bench.py`: it calls the collectives through `torch.distributed`, the way your program will, so its numbers are what your program gets - [Other collectives](#other-collectives) shows where that differs from `nccl-tests`. If you're writing code that calls NCCL directly, such as a custom communication kernel or a C++/CUDA layer on top of NCCL, use `nccl-tests`, which calls the NCCL C API the same way your code will.

`MPI=0` is fine for a single node, and `NCCL_HOME` points at whichever NCCL you want to test - the one PyTorch uses being the convenient choice, since that is what your training will actually use. pip-installed PyTorch gets it from the `nvidia-nccl` wheel, which as of `nvidia-nccl-cu13==2.30.7` ships `libnccl.so.2` but no `libnccl.so`, so give the linker a `libnccl.so` next to the headers:

```bash
git clone https://github.com/NVIDIA/nccl-tests
cd nccl-tests
NCCL_PIP=$(python -c "import nvidia.nccl; print(list(nvidia.nccl.__path__)[0])")
mkdir -p nccl-home/lib
ln -s $NCCL_PIP/include nccl-home/include
ln -s $NCCL_PIP/lib/libnccl.so.2 nccl-home/lib/libnccl.so
make -j MPI=0 NCCL_HOME=$PWD/nccl-home
export LD_LIBRARY_PATH=$NCCL_PIP/lib:$LD_LIBRARY_PATH
```

That puts one binary per collective under `build/` - `all_reduce_perf`, `all_gather_perf`, `reduce_scatter_perf`, `alltoall_perf` and others. The [`LD_LIBRARY_PATH`](https://github.com/stas00/the-art-of-debugging/tree/master/compiled-programs#ld_library_path) line makes them load that same NCCL at run time rather than a system one - check the `NCCL version` line they print. A default run times back-to-back calls, which matches `torch-dist-bench.py`'s default timing, and `-R 2` registers the buffers as a symmetric memory window, which matches `torch-dist-bench.py --sym-mem`.

### nvbandwidth

[NVIDIA/nvbandwidth](https://github.com/NVIDIA/nvbandwidth) measures point-to-point bandwidth between hosts and accelerators - the closest thing to a direct reading of a single link, as opposed to a collective's aggregate:

```bash
git clone https://github.com/NVIDIA/nvbandwidth
cd nvbandwidth
cmake . && make
```

Run it with no arguments for the full sweep, `./nvbandwidth -l` to list the testcases, or `-t <testcase>` to run just one. `-i N` raises the iteration count from its default of 3.

note: `host_to_device_memcpy_ce` measures whatever the host-to-device path happens to be on that platform - PCIe on an x86 host with PCIe-attached accelerators, NVLink-C2C on a Grace-Blackwell system. Same command, an order of magnitude apart, so read the number against the fabric the machine actually uses.

### p2pBandwidthLatencyTest

[p2pBandwidthLatencyTest](https://github.com/NVIDIA/cuda-samples/tree/master/cpp/5_Domain_Specific/p2pBandwidthLatencyTest) from CUDA samples is a low-level accelerator-to-accelerator benchmark:

```bash
git clone https://github.com/NVIDIA/cuda-samples/
cd cuda-samples/cpp/5_Domain_Specific/p2pBandwidthLatencyTest
nvcc -o p2pBandwidthLatencyTest p2pBandwidthLatencyTest.cu -I ../../../Common
```

note: this repository reorganized its layout - the samples used to live under `Samples/` and are now under `cpp/`. If the `cd` fails, `find . -name p2pBandwidthLatencyTest.cu` will locate it. `Common` is still at the repository root, so the `-I` path is unchanged.

### Finding slow links

A link that works but runs slower than its peers - an accelerator with one of its NVLinks down, a NIC on a bad cable, a switch port dropping packets - slows every collective that crosses it, and a collective benchmark can't name it: [torch-dist-bench.py](torch-dist-bench.py) and [nccl-tests](#nccl-tests) report the slowest bandwidth for the whole group. To identify the slow link, measure each link on its own, one direction at a time, and compare it with the links of the same kind: the same accelerator pair on the other nodes, the same NIC on the other node pairs. The tools above do the measuring; this is how to point them at every link.

#### Within a node

[nvbandwidth](#nvbandwidth) copies between every pair of accelerators, one pair at a time, and each direction as its own copy:

```bash
./nvbandwidth -t device_to_device_memcpy_write_ce -t device_to_device_memcpy_read_ce
```

On an 8x H200 node, the first of its 2 matrices:

```
Running device_to_device_memcpy_write_ce.
memcpy CE GPU(row) <- GPU(column) bandwidth (GB/s)
           0         1         2         3         4         5         6         7
 0       N/A    396.38    396.36    396.34    396.34    396.38    396.32    396.27
 1    396.40       N/A    396.40    396.38    396.36    396.38    396.42    396.40
 2    396.45    396.34       N/A    396.45    396.42    396.45    396.43    396.43
 3    396.47    396.34    396.36       N/A    396.42    396.40    396.42    396.38
 4    396.42    396.31    396.36    396.29       N/A    396.43    396.42    396.43
 5    396.43    396.38    396.40    396.36    396.34       N/A    396.38    396.38
 6    396.40    396.32    396.36    396.31    396.36    396.38       N/A    396.32
 7    396.45    396.31    396.27    396.31    396.32    396.32    396.34       N/A
```

Each testcase prints a matrix of GB/s, and the line above it says which way it reads: `GPU(row) <- GPU(column)` for `write_ce`, whose rows are the receivers, and `GPU(row) -> GPU(column)` for `read_ce`, whose rows are the senders. Each cell is the median of 3 samples (`-i` sets how many). Run it on every node and compare each cell with the same cell on the other nodes, and with the other cells of its node:

- one slow cell: the path between those 2 accelerators
- a slow row, or a slow column: that accelerator's links, sending or receiving
- a whole node slow: its NVSwitches or baseboard

On a healthy 8x H200 node every cell of 3 runs was within 396.27-396.49 GB/s for `write_ce` and 393.62-394.02 for `read_ce`, a spread of 0.06% and 0.10%; the 2 testcases took 37-48 s.

On 4 such nodes, run at the same time, the 224 cells of each testcase were within 395.96-396.49 GB/s and 393.47-394.02, a spread of 0.13% and 0.14%, and no NVLink error counter moved: no slow link inside any of them.

On an HGX board of 8 accelerators each one's NVLinks go to the NVSwitches, not to the other accelerators - 18 links to 4 switches on H100/H200, to 2 on B200 - so a link that is down slows all the pairs of its accelerator, a row and a column, rather than one cell. Where each pair has its own link - AMD MI300X's xGMI, 4-accelerator HGX boards - a bad link is one cell; on AMD use [TransferBench](https://github.com/ROCm/TransferBench)'s `a2a` preset, which prints the same kind of matrix.

The `_sm` testcases do the same copies with a kernel instead of the copy engines - on the H200 node 372-375 GB/s, 6% below the copy engines; `device_to_device_bidirectional_memcpy_write_ce` copies both ways at once and prints each direction (`Write1`, `Write2`) and their total, 783.5-783.8 GB/s there.

Two commands complete the picture: `nvidia-smi nvlink -s` prints each link's speed, or `<inactive>` for a link that is down, and `nvidia-smi nvlink -e` its error counts - read them before and after the run, as only an increase during it says anything.

#### Between nodes

[`ib_write_bw`](../README.md#measuring-the-inter-node-fabric-on-its-own) measures one NIC to one NIC, out of accelerator memory with `--use_cuda=<gpu>`, on InfiniBand, RoCE and EFA (`-c SRD`). The distribution's `perftest` package is built without CUDA, so build it from source on each node:

```bash
git clone https://github.com/linux-rdma/perftest
cd perftest
./autogen.sh && ./configure CUDA_H_PATH=/usr/local/cuda/include/cuda.h && make -j
```

`configure` needs the `pciutils` headers (`apt-get install libpci-dev` on Debian and Ubuntu) and stops with "pciutils header files not found" without them.

On a rail-optimized fabric NIC k of every node is cabled to the same leaf switch, and those NICs form rail k. Test each rail between the 2 nodes: NIC k on one node with NIC k on the other, all NICs at once, each on its own port, each with its buffer in the memory of the accelerator next to it. On InfiniBand `nvidia-smi topo -m` shows which NIC sits next to which accelerator, but on EFA it lists none of the NICs. There, compare their PCIe paths:

```bash
for d in /sys/class/infiniband/*; do
  echo "$(basename $d) $(readlink -f $d/device)"; done
for b in $(nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader)
do readlink -f /sys/bus/pci/devices/$(tr A-F a-f <<< ${b#0000}); done
```

A NIC and an accelerator whose paths share the same PCIe switch are neighbors. For one pair of nodes, NIC `k` and its neighbor accelerator `$GPU`:

```bash
# node A, the server
./ib_write_bw -d $NIC -p $((18515+k)) --use_cuda=$GPU --report_gbits -D 10
# node B, the client
./ib_write_bw -d $NIC -p $((18515+k)) --use_cuda=$GPU --report_gbits -D 10 $NODE_A
```

On EFA add `-c SRD` to both commands.

To cover every pair of nodes, pair them round-robin, so that every 2 nodes meet once and no node is in 2 pairs of a round: N-1 rounds of N/2 pairs for an even number N of nodes, the circle method that [SuperBench](https://www.usenix.org/system/files/atc24-xiong.pdf) and NVIDIA's ClusterKit use. With an odd N, add a dummy node, which makes N rounds; the node paired with the dummy sits that round out. Run all the pairs of a round at once: a switch that lost some of its uplinks slows the pairs only when they load it together.

`-D 10` runs each test for 10 seconds, as the host-memory NIC check of Azure's [azurehpc-health-checks](https://github.com/Azure/azurehpc-health-checks/blob/c80a2bd2079cd098322184b677ee4dd4df188716/customTests/azure_ib_write_bw_non_gdr.nhc#L12) does. Left at its defaults - 5000 messages of 64 KiB, about 14 ms at 185 Gb/s - a test ends before the next pair of its round has started, and reads lower: on one 8x H200 node, 4 tests at once read 182.57-185.87 Gb/s with the defaults, a spread of 1.8%, and 188.13-188.31 Gb/s with `-D 10`, a spread of 0.1%. The client measures one direction, so run each pair twice, with the roles swapped.

On 4 nodes of 8x H200, each with 16 EFA adapters of 200 Gbps (2 per accelerator, so 16 rails), the 3 rounds took about 45 s per direction. The median Gbps of the 16 adapters of each node pair, sender in the row:

| sender \ receiver | node-0 | node-1 | node-2 | node-3 |
| :---------------- | -----: | -----: | -----: | -----: |
| node-0            |        | 182.13 | 182.05 | 182.00 |
| node-1            | 182.09 |        | 192.51 | 192.50 |
| node-2            | 182.53 | 193.01 |        | 193.00 |
| node-3            | 182.38 | 192.48 | 192.48 |        |

Each cell's 16 adapters were within 3.8 Gbps of each other with node-0 and within 0.6 Gbps without it.

Compare each node's pairs with the pairs it isn't in first. Comparing each result with the median of its rail misses a slow node on a small cluster: with 4 nodes a node is in half of every rail's results, so the rail's median falls with it. Above, node-0's pairs read 182 Gbps and the others 192.5, and the median of each rail came out at about 188, less than 5% from either - nothing stood out. Against the pairs without it, node-0 is 5.4% below. Then compare each result with the others of its node pair and of its rail, to tell a NIC from its node:

- a NIC slow with every partner: that NIC, its cable or its switch port
- a pair slow on one rail only: the path between those 2 NICs
- a node slow on every rail with every partner: the node
- a pair slow only while the round runs: a shared uplink - run it alone to tell

How far below the others is slow? The tools that judge one link at a time draw the line at 3-7%: AMD's TransferBench health check fails a GPU-to-GPU link below 97% of its expected rate, Microsoft's [SuperBench](https://github.com/microsoft/superbenchmark/blob/main/docs/user-tutorial/data-diagnosis.md) flags a metric more than 5% below its baseline, NVIDIA's [InfiniBand bring-up](https://networking-docs.nvidia.com/ibclusterbringupproc/performance-testing) wants the worst pair at 95% of line rate or better, and [ClusterKit](https://networking-docs.nvidia.com/hpcxum/2.52/running-clusterkit) marks a pair below 93% of the best one. So call a link inside a node a suspect at 3% below the median of its kind and a NIC at 5%: both are many times the noise measured above, 0.1% for `nvbandwidth` and 0.1% for `ib_write_bw -D 10`. Two wider margins answer other questions: the papers on slow training jobs, [Greyhound](https://www.usenix.org/system/files/atc25-wu-tianyuan.pdf) among them, call a job slow at 1.1 times its median, and NCCL's own InfiniBand check [flags a NIC](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/diagnostics/ib_write_bw.cc#L371-L374) more than 30% off the median, which catches one at half its rate but not one 5% short.

Rerun a suspect before calling it: most slowdowns in a shared cluster are congestion that passes ([Greyhound](https://www.usenix.org/system/files/atc25-wu-tianyuan.pdf) found 42 of 43 to be). Rerun its node pair 3 times without the other pairs of its round, still with every NIC of both nodes loaded, as in the round. Greyhound repeats its validation 3 times, and [Hostping](https://www.usenix.org/system/files/nsdi23-liu-kefei.pdf) calls a link flapping when 3 tests in a row disagree about it. Slow in all 3 reruns is slow - a NIC or a node, placed as above; slow in some is flapping, not healthy. As within a node, read the NIC error counters before and after: `symbol_error`, `link_downed`, `link_error_recovery` and `port_rcv_errors` under `/sys/class/infiniband/*/ports/*/counters/`, and `rdma -p statistic show` on EFA.

To tell a slow node's NICs from its way into the fabric, loop them back inside the node: on a node of 16 NICs, NIC k to NIC k+8 for k from 0 to 7, server and client both on that node (`localhost` in place of the server's address), all at once. Node-0 above, rerun with node-1 3 times without the other pairs, read 182.07-182.48 Gbps every time while node-2 with node-3 read 192.45-193.01, so the other pairs weren't what held it back. Looped back inside itself it read 188.07-188.35 Gbps, the same as node-2's 188.17-188.35: its NICs, their PCIe and its accelerator memory kept up, and the shortfall showed only between nodes. EFA counted 15,034 retransmitted packets from node-0 over the rounds against 169-7,785 from the others - more, but 0.001% of the 1.34 billion or so it sent, too few to account for 5% by themselves.

Load every NIC of a node at once, not one per accelerator. Its pair with node-1, rerun with 1 NIC, read 192.92-193.10 Gbps, like the others' 193.59-194.72; with 8 at once, one per accelerator, 193.47-193.63 against the others' 193.80-194.93; only with all 16 did it fall, to 180.28-183.50 Gbps per NIC, about 2.9 Tbps over the 16 against the others' 3.08. A node that can't carry its full load shows only under its full load.

Rerun once an hour for 12 hours, node-0's pairs read 182.07-182.56 Gbps median every hour against the others' 192.59-192.63, 5.2-5.5% short each time: a slow node, not a flapping one.

On InfiniBand with NVIDIA's HPC-X installed, [ClusterKit](https://networking-docs.nvidia.com/hpcxum/2.52/running-clusterkit) does these rounds itself, `-z` pairing accelerator i with accelerator i, and retests the pairs it finds below 93% of the best one.

`ib_write_bw` needs an RDMA verbs device, one of the entries under `/sys/class/infiniband/`; fabrics without one, such as GPUDirect-TCPX, can run the same rounds through NCCL instead. In each round, run one `torch-dist-bench.py --collectives batch_isend_irecv` job per accelerator index of each node pair, with one rank on each node, all the jobs of the round at once; each job sends both ways at once. NCCL picks the NICs, so this test doesn't make sure that every NIC is loaded. On the 4 nodes above, with 2 NICs of 200 Gbps (25 GBps) per accelerator, the medians of the accelerator pairs at 16 GiB were 23.8-24.7 GBps, about one NIC's rate, with single results up to 36.6, and node-0's pairs read like the others: the test missed the shortfall that `ib_write_bw` found with all 16 NICs loaded.




## Crucial reproducibility requirements

The most important requirements for a series of successful experiments is to be able to reproduce the experiment environment again and again while changing only one or a few setup variables.

Therefore when you try to figure out whether some change will improve performance or make it worse, you must figure out how to keep things stable.

For example, you need to find a way to keep the network usage from fluctuating. On a shared internode network the exact same setup yields different throughput depending on how many other users are using the network, so benchmark on a network nobody else is using, e.g. a dedicated partition with an isolated network - [Shared internode network](../README.md#shared-internode-network) tells how this stalled the optimizations before BLOOM-176B training.
