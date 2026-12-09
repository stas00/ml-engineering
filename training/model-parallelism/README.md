# Model Parallelism


## Parallelism overview

In the modern Machine Learning the various approaches to parallelism are used to:

1. Overcome GPU memory limitations. Examples:
   - fit very large models - e.g., t5-11b is 45GB in just model params
   - fit very long sequences - e.g., 128Ki context length for Llama 3.1 models
2. significantly speed up training - finish training that would take a year in hours

We will first discuss in depth various 1D parallelism techniques and their pros and cons and then look at how they can be combined into 2D and 3D parallelism to enable an even faster training and to support even bigger models. Various other powerful alternative approaches will be presented.

While the main concepts most likely will apply to any other framework, this article is focused on PyTorch-based implementations.

Two main approaches are used to enable training and inferring models that are bigger than the accelerator's memory:
1. 3D parallelism - very network efficient, but can be very invasive into the modeling code and require a lot more work to make it work correctly
2. ZeRO parallelism - not very network efficient, but requires close to zero changes to the modeling code and very easy to make to work.

## Scalability concepts

The following is the brief description of the main concepts that will be described later in depth in this document.

1. [Data Parallelism](#data-parallelism) (DP) - the same setup is replicated multiple times, and each being fed a slice of the data. The processing is done in parallel and all setups are synchronized at the end of each training step.
2. [TensorParallelism](#tensor-parallelism) (TP) - each tensor is split up into multiple chunks, so instead of having the whole tensor reside on a single GPU, each shard of the tensor resides on its designated GPU. During forward and backward processing the shards execute concurrently and exchange partial activations or gradients at layer-specific boundaries, often using all-reduce, all-gather, or reduce-scatter rather than synchronizing only at the end of the step. This is what one may call horizontal parallelism, as the splitting happens on horizontal level. See the [PyTorch Tensor Parallel tutorial](https://docs.pytorch.org/tutorials/intermediate/TP_tutorial.html).
3. [PipelineParallelism](#pipeline-parallelism) (PP) - the model is split up vertically (layer-level) across multiple GPUs, so that only one or several layers of the model are places on a single GPU. Each GPU processes in parallel different stages of the pipeline and working on a small chunk of the batch.
4. [Zero Redundancy Optimizer](#zero-data-parallelism) (ZeRO) - Also performs sharding of the tensors somewhat similar to TP, except the whole tensor gets reconstructed in time for a forward or backward computation, therefore the model doesn't need to be modified. It also supports various offloading techniques to compensate for limited GPU memory. Sharded DDP is another name for the foundational ZeRO concept as used by various other implementations of ZeRO.
5. [Sequence Parallelism](#sequence-parallelism) - training on long input sequences requires huge amounts of GPU memory. This technique splits the processing of a single sequence across multiple GPUs.
6. [Expert Parallelism](#expert-parallelism) - Mixture-Of-Experts (MoE) can be partitioned so that each expert has a dedicated GPU (or several of them).

The introduction sections of this paper is probably one of the best explanations I have found on most common parallelism techniques [Breadth-First Pipeline Parallelism](https://arxiv.org/abs/2211.05953).

## Data Parallelism

### DDP

Most users with just 2 GPUs already enjoy the increased training speed up thanks to `DataParallel` (DP) and `DistributedDataParallel` (DDP) that are almost trivial to use. This is a built-in feature of PyTorch.

For details see [DistributedDataParallel](https://docs.pytorch.org/docs/stable/generated/torch.nn.parallel.DistributedDataParallel.html)

See [Data-parallel patterns](../../network/exposed-communication.md#data-parallel-patterns) for how much of DDP's gradient all-reduce overlaps with backward, and how much it slows a training step down.

### ZeRO Data Parallelism

ZeRO-powered data parallelism (ZeRO-DP) is described on the following diagram from this [blog post](https://www.microsoft.com/en-us/research/blog/zero-deepspeed-new-system-optimizations-enable-training-models-with-over-100-billion-parameters/)
![DeepSpeed-Image-1](images/parallelism-zero.png)

It can be difficult to wrap one's head around it, but in reality the concept is quite simple. This is just the usual `DataParallel` (DP), except, instead of replicating the full model params, gradients and optimizer states, each GPU stores only a slice of it.  And then at run-time when the full layer params are needed just for the given layer, all GPUs synchronize to give each other parts that they miss - this is it.

Consider this simple model with 3 layers, where each layer has 3 params:
```
La | Lb | Lc
---|----|---
a0 | b0 | c0
a1 | b1 | c1
a2 | b2 | c2
```
Layer La has weights a0, a1 and a2.

If we have 3 GPUs, the Sharded DDP (= ZeRO-DP) splits the model onto 3 GPUs like so:

```
GPU0:
La | Lb | Lc
---|----|---
a0 | b0 | c0

GPU1:
La | Lb | Lc
---|----|---
a1 | b1 | c1

GPU2:
La | Lb | Lc
---|----|---
a2 | b2 | c2
```

In a way this is the same horizontal slicing, as tensor parallelism, if you imagine the typical DNN diagram. Vertical slicing is where one puts whole layer-groups on different GPUs. But it's just the starting point.

Now each of these GPUs will get the usual mini-batch as it works in DP:
```
x0 => GPU0
x1 => GPU1
x2 => GPU2
```

The inputs are unmodified - they think they are going to be processed by the normal model.

First, the inputs hit the layer La.

Let's focus just on GPU0: x0 needs a0, a1, a2 params to do its forward path, but GPU0 has only a0 - it gets sent a1 from GPU1 and a2 from GPU2, bringing all pieces of the model together.

In parallel, GPU1 gets mini-batch x1 and it only has a1, but needs a0 and a2 params, so it gets those from GPU0 and GPU2.

Same happens to GPU2 that gets input x2. It gets a0 and a1 from GPU0 and GPU1, and with its a2 it reconstructs the full tensor.

All 3 GPUs get the full tensors reconstructed and a forward happens.

As soon as the calculation is done, the data that is no longer needed gets dropped - it's only used during the calculation. The reconstruction is done efficiently via a pre-fetch.

And the whole process is repeated for layer Lb, then Lc forward-wise, and then backward Lc -> Lb -> La.

To me this sounds like an efficient group backpacking weight distribution strategy:

1. person A carries the tent
2. person B carries the stove
3. person C carries the axe

Now each night they all share what they have with others and get from others what they don't have, and in the morning they pack up their allocated type of gear and continue on their way. This is Sharded DDP / ZeRO DP.

Compare this strategy to the simple one where each person has to carry their own tent, stove and axe, which would be far more inefficient. This is DataParallel (DP and DDP) in PyTorch.

While reading the literature on this topic you may encounter the following synonyms: Sharded, Partitioned.

If you pay close attention the way ZeRO partitions the model's weights - it looks very similar to tensor parallelism which will be discussed later. This is because it partitions/shards each layer's weights, unlike vertical model parallelism which is discussed next.

See [Data-parallel patterns](../../network/exposed-communication.md#data-parallel-patterns) for how DeepSpeed ZeRO-1, ZeRO-2 and ZeRO-3 and PyTorch FSDP2 compare: how much of their communication overlaps with the compute, how much they slow a training step down, and what DeepSpeed's `overlap_comm` and `reduce_bucket_size` change.

Implementations of ZeRO-DP stages 1+2+3:
- [DeepSpeed](https://www.deepspeed.ai/tutorials/zero/)
- [PyTorch](https://docs.pytorch.org/docs/stable/fsdp.html) (originally it was implemented in [FairScale](https://github.com/facebookresearch/fairscale/) and later it was upstreamed into the PyTorch core)
- [torchtitan](https://github.com/pytorch/torchtitan)

DeepSpeed ZeRO Integration:
- [HF Trainer integration](https://huggingface.co/docs/transformers/main_classes/deepspeed)
- [Accelerate](https://huggingface.co/docs/accelerate/usage_guides/deepspeed)
- [PyTorch Lightning](https://lightning.ai/docs/pytorch/stable/advanced/model_parallel/deepspeed.html)
- [Determined.AI](https://github.com/determined-ai/determined/tree/main/docs/model-dev-guide/api-guides/apis-howto/deepspeed)

FSDP Integration:
- [HF Trainer integration](https://huggingface.co/docs/transformers/main/en/fsdp)
- [Accelerate](https://huggingface.co/docs/accelerate/main/en/usage_guides/fsdp)
- [PyTorch Lightning](https://lightning.ai/docs/pytorch/stable/advanced/model_parallel/fsdp.html)
- [torchtitan](https://github.com/pytorch/torchtitan)

Important papers:

DeepSpeed and ZeRO in general:
- [ZeRO: Memory Optimizations Toward Training Trillion Parameter Models](https://arxiv.org/abs/1910.02054)
- [ZeRO-Offload: Democratizing Billion-Scale Model Training](https://arxiv.org/abs/2101.06840)
- [ZeRO-Infinity: Breaking the GPU Memory Wall for Extreme Scale Deep Learning](https://arxiv.org/abs/2104.07857)
- [ZeRO++: Extremely Efficient Collective Communication for Giant Model Training](https://arxiv.org/abs/2306.10209)
- [DeepSpeed Ulysses: System Optimizations for Enabling Training of Extreme Long Sequence Transformer Models](https://arxiv.org/abs/2309.14509)
- [AMSP: Reducing Communication Overhead of ZeRO for Efficient LLM Training](https://arxiv.org/abs/2311.00257)

PyTorch:
- [PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel](https://arxiv.org/abs/2304.11277)

Main DeepSpeed ZeRO Resources:
- [Project's github](https://github.com/deepspeedai/DeepSpeed)
- [Usage docs](https://www.deepspeed.ai/getting-started/)
- [API docs](https://deepspeed.readthedocs.io/en/latest/index.html)
- [Blog posts](https://www.microsoft.com/en-us/research/search/?q=deepspeed)

#### Overcoming the huge global batch size issue

If you use, say, 1024 accelerators, you'll have tiny shards per accelerator and a ton of free memory for micro-batch-size (MBS), let's say you can fit MBS=32 - you end up with GBS=32k - most likely not what you want.

So you either need to deploy [Tensor Parallelism](#tensor-parallelism) which is non-trivial to implement, or often it's much simpler to deploy [Sequence Parallelism](#sequence-parallelism). I'm yet to try it in action, but so far what I gathered is for:

- DeepSpeed ZeRO use [DeepSpeed-Ulysses](#deepspeed-ulysses-sp)
- [Arctic Long Sequence Training](#arctic-long-sequence-training)
- FSDP use [Paged Ring Attention](https://github.com/lucidrains/ring-attention-pytorch) ([paper](https://arxiv.org/abs/2402.08268))

Please note that most likely it won't be as efficient as [Tensor Parallelism](#tensor-parallelism) - but I don't yet know of the actual additional overhead.

#### ZeRO with multiple replicas

By default ZeRO uses all GPUs to create a single model replica - that's the model is spread out across all GPUs. Which leads to various limitations such as:

1. the global batch size is inflexible - it's always a function of `total_gpus*micro_batch_size` - which on large clusters could lead to a huge global batch size which might be detrimental for efficient convergence. Granted one could use a tiny micro batch size to keep the global batch size in check, but this leads to smaller matrices on each GPU which results in less efficient compute
2. the much faster intra-node networking is not being benefited from since the slower inter-node network defines the overall speed of communications.

[ZeRO++](https://arxiv.org/abs/2306.10209) solves the 2nd limitation by introducing Hierarchical Weight Partition for ZeRO (hpZ). In this approach instead of spreading whole model weights across all the GPUs, each model replica is restricted to a single node. This increases the memory usage by the total number of nodes, but now the 2x `all_gather` calls to gather the sharded components are performed over a much faster intra-node connection. Only the `reduce_scatter` to aggregate and redistribute gradients is performed over the slower inter-node network.

The first limitation doesn't exactly get fixed since the overall global batch size remains the same, but since each replica is more efficient and because the additional memory pressure is likely to limit the possible micro batch size on each GPU, this overall should improve the throughput of the system.

PyTorch FSDP has this feature implemented in [shardingStrategy.HYBRID_SHARD](https://docs.pytorch.org/docs/stable/fsdp.html)

Papers:

- [ZeRO++: Extremely Efficient Collective Communication for Giant Model Training](https://arxiv.org/abs/2306.10209)
- [PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel](https://arxiv.org/abs/2304.11277)


#### ZeRO variations

Published papers that propose modifications to the ZeRO protocol:

- [MiCS: Near-linear Scaling for Training Gigantic Model on Public Cloud](https://arxiv.org/abs/2205.00119) (2022)
- [AMSP: Super-Scaling LLM Training via Advanced Model States Partitioning](https://arxiv.org/abs/2311.00257) (2023)




## Pipeline Parallelism methods

### Naive Model Parallelism (Vertical)

Naive Model Parallelism (MP) is where one spreads groups of model layers across multiple GPUs. The mechanism is relatively simple - switch the desired layers `.to()` the desired devices and now whenever the data goes in and out those layers switch the data to the same device as the layer and leave the rest unmodified.

We refer to it as Vertical MP, because if you remember how most models are drawn, we slice the layers vertically. For example, if the following diagram shows an 8-layer model:

```
===================  ===================
|  0 | 1 | 2 | 3  |  |  4 | 5 | 6 | 7  |
===================  ===================
        gpu0                 gpu1
```
we just sliced it in 2 vertically, placing layers 0-3 onto GPU0 and 4-7 to GPU1.

Now while data travels from layer 0 to 1, 1 to 2 and 2 to 3 this is just the normal model. But when data needs to pass from layer 3 to layer 4 it needs to travel from GPU0 to GPU1 which introduces a communication overhead. If the participating GPUs are on the same compute node (e.g. same physical machine) this copying is pretty fast, but if the GPUs are located on different compute nodes (e.g. multiple machines) the communication overhead could be significantly larger.

Then layers 4 to 5 to 6 to 7 are as a normal model would have and when the 7th layer completes we often need to send the data back to layer 0 where the labels are (or alternatively send the labels to the last layer). Now the loss can be computed and the optimizer can do its work.

Problems:
- the main deficiency and why this one is called "naive" MP, is that all but one GPU is idle at any given moment. So if 4 GPUs are used, it's almost identical to quadrupling the amount of memory of a single GPU, and ignoring the rest of the hardware. Plus there is the overhead of copying the data between devices. So 4x 6GB cards provide roughly the same aggregate capacity for partitioned layer state as 1x 24GB card, but the single card will complete the training faster because it avoids inter-device transfers. Naive MP is mainly a capacity technique: it can make a workload fit when its layer-associated training state exceeds one GPU's memory, provided each partition and its activations fit on the assigned GPU.
- shared embeddings may need to get copied back and forth between GPUs.

### Pipeline Parallelism

Pipeline Parallelism (PP) is almost identical to a naive MP, but it solves the GPU idling problem, by chunking the incoming batch into micro-batches and artificially creating a pipeline, which allows different GPUs to concurrently participate in the computation process.

The following illustration from the [GPipe paper](https://research.google/blog/introducing-gpipe-an-open-source-library-for-efficiently-training-large-scale-neural-network-models/) shows the naive MP on the top, and PP on the bottom:

![mp-pp](images/parallelism-gpipe-bubble.png)

It's easy to see from the bottom diagram how PP has less dead zones, where GPUs are idle. The idle parts are referred to as the "bubble".

Both parts of the diagram show a parallelism that is of degree 4. That is 4 GPUs are participating in the pipeline. So there is the forward path of 4 pipe stages F0, F1, F2 and F3 and then the return reverse order backward path of B3, B2, B1 and B0.

PP introduces a new hyper-parameter to tune and it's `chunks` which defines how many chunks of data are sent in a sequence through the same pipe stage. For example, in the bottom diagram you can see that `chunks=4`. GPU0 performs the same forward path on chunk 0, 1, 2 and 3 (F0,0, F0,1, F0,2, F0,3) and then it waits for other GPUs to do their work and only when their work is starting to be complete, GPU0 starts to work again doing the backward path for chunks 3, 2, 1 and 0 (B0,3, B0,2, B0,1, B0,0).

Note that conceptually this is the same concept as gradient accumulation steps (GAS). PyTorch uses `chunks`, whereas DeepSpeed refers to the same hyper-parameter as GAS.

Because of the chunks, PP introduces the concept of micro-batches (MBS). DP splits the global data batch size into mini-batches, so if you have a DP degree of 4, a global batch size of 1024 gets split up into 4 mini-batches of 256 each (1024/4). And if the number of `chunks` (or GAS) is 32 we end up with a micro-batch size of 8 (256/32). Each Pipeline stage works with a single micro-batch at a time.

To calculate the global batch size of the DP + PP setup we then do: `mbs*chunks*dp_degree` (`8*32*4=1024`).

Let's go back to the diagram.

With `chunks=1` you end up with the naive MP, which is very inefficient. With a very large `chunks` value you end up with tiny micro-batch sizes which could be not every efficient either. So one has to experiment to find the value that leads to the highest efficient utilization of the GPUs.

While the diagram shows that there is a bubble of "dead" time that can't be parallelized because the last `forward` stage has to wait for `backward` to complete the pipeline, the purpose of finding the best value for `chunks` is to enable a high concurrent GPU utilization across all participating GPUs which translates to minimizing the size of the bubble.

The choice of the schedule is critical to the efficient performance, with the most common schedules being in the order of invention:

- sequential [Gpipe: Efficient training of giant neural networks using pipeline parallelism](https://arxiv.org/abs/1811.06965)
- interleaved 1F1B [Pipedream: Fast and efficient pipeline parallel dnn training](https://arxiv.org/abs/1806.03377)
- looped, depth-first [Efficient large-scale language model training on GPU clusters using Megatron-LM](https://arxiv.org/abs/2104.04473)
- breadth-first [Breadth-First Pipeline Parallelism](https://arxiv.org/abs/2211.05953)
- Llama 3 training used a combination of depth and breadth first for best performance and also allowed them to progressively modify the global batch size as the training progressed, which is typically very difficult to accomplish with PP. See [The Llama 3 Herd of Models](https://arxiv.org/abs/2407.21783) section 3.3.2 Parallelism for Model Scaling.

Here is for example an interleaved pipeline:

![interleaved-pipeline-execution](images/parallelism-sagemaker-interleaved-pipeline.png)

Here the bubble (idle time) is further minimized by prioritizing backward passes.

It's used by DeepSpeed and SageMaker to name a few.

[DeepSeek v3](https://arxiv.org/abs/2412.19437) introduced an even more efficient PP via DualPipe that reduces the bubble size and succeeds at a better compute/comms overlap. See section 3.2.1 of the paper for the specific details.

![dualpipe](images/parallelism-pp-dualpipe.png)
([source](https://arxiv.org/abs/2412.19437))

See [Pipeline parallelism's exposed communication](../../network/exposed-communication.md#pipeline-parallelisms-exposed-communication) for how much of the sends and receives between the pipeline stages overlaps with the compute within a node and across 2 nodes, and how much more time the bubble costs.

### PP practical caveats

Regardless of which PP stack you use, several constraints keep showing up:

- have to modify the model quite heavily, because the normal module graph has to be cut into pipeline stages - some APIs still want something close to an `nn.Sequential` of stages - which may require changes to the design of the model.
- stage boundaries are restricted in what they can pass. If you had a bunch of python variables flowing through the first stage of a single-process forward, you will have to find a way around it. Typical interfaces expect either a single Tensor or a tuple of Tensors as stage inputs and outputs, and those tensors must have a batch size as the very first dimension, since the pipeline is going to chunk the mini-batch into micro-batches.
- conditional control flow at the level of pipe stages is not possible - e.g., Encoder-Decoder models like T5 require special workarounds to handle a conditional encoder stage.
- have to arrange each layer so that the output of one stage becomes an input to the next.
- The first stage contains a heavy embedding which can be quite huge if the vocabulary is large - and this may require a custom splicing so that the first stage will contain less transformer blocks than other stages.

Modern stacks ease some of the boilerplate, but they do not remove these structural constraints.

### Where to get PP today

The practical choices are production training stacks with their own PP, and PyTorch's composable API:

- [Megatron-LM](https://github.com/NVIDIA/Megatron-LM) - battle-tested PP (interleaved 1F1B and related schedules); model-specific, no separate public Pipe-style API
- [DeepSpeed](https://www.deepspeed.ai/tutorials/pipeline/) - PP as part of the DeepSpeed stack (often combined with ZeRO)
- [torch.distributed.pipelining](https://docs.pytorch.org/docs/stable/distributed.pipelining.html) - PyTorch's current PP toolkit (migrated from [PiPPy](https://github.com/pytorch/pippy)); still **alpha** / API may change. Splits general models, ships schedules including GPipe, 1F1B, interleaved 1F1B, looped BFS, and DualPipeV (DeepSeek-style), and composes with DP/FSDP/TP - see [torchtitan](https://github.com/pytorch/torchtitan) for a 3D-parallel Llama example
- [torchtitan](https://github.com/pytorch/torchtitan) / [nanotron](https://github.com/huggingface/nanotron) - full training stacks that use modern PP
- [DeepSeek DualPipe](https://github.com/deepseek-ai/DualPipe) - the schedule from [DeepSeek-V3](https://arxiv.org/abs/2412.19437) (also appears as `ScheduleDualPipeV` in `torch.distributed.pipelining`)
- [SageMaker](https://arxiv.org/abs/2111.05972) - proprietary, AWS-only


### Related reading

- [Pipeline-Parallelism: Distributed Training via Model Partitioning](https://siboehm.com/articles/22/pipeline-parallel-training)



## Tensor Parallelism

In Tensor Parallelism each GPU processes only a slice of a tensor and only aggregates the full tensor for operations that require the whole thing.

In this section we use concepts and diagrams from the [Megatron-LM](https://github.com/NVIDIA/Megatron-LM) paper: [Efficient Large-Scale Language Model Training on GPU Clusters](https://arxiv.org/abs/2104.04473).

The main building block of any transformer is a fully connected `nn.Linear` followed by a nonlinear activation `GeLU`.

Following the Megatron's paper notation, we can write the dot-product part of it as `Y = GeLU(XA)`, where `X` and `Y` are the input and output vectors, and `A` is the weight matrix.

If we look at the computation in matrix form, it's easy to see how the matrix multiplication can be split between multiple GPUs:
![Parallel GEMM](images/parallelism-tp-parallel_gemm.png)

If we split the weight matrix `A` column-wise across `N` GPUs and perform matrix multiplications `XA_1` through `XA_n` in parallel, then we will end up with `N` output vectors `Y_1, Y_2, ..., Y_n` which can be fed into `GeLU` independently:
![independent GeLU](images/parallelism-tp-independent-gelu.png)

Using this principle, we can update an MLP of arbitrary depth, without the need for any synchronization between GPUs until the very end, where we need to reconstruct the output vector from shards. The Megatron-LM paper authors provide a helpful illustration for that:
![parallel shard processing](images/parallelism-tp-parallel_shard_processing.png)

Parallelizing the multi-headed attention layers is even simpler, since they are already inherently parallel, due to having multiple independent heads!
![parallel self-attention](images/parallelism-tp-parallel_self_attention.png)

Important: TP requires very fast network, and therefore since typically intra-node networks are much faster than inter-node networks it's not advisable to do TP across nodes. Practically, if a node has 4 GPUs, the highest TP degree is therefore 4. If you need a TP degree of 8, you need to use nodes that have at least 8 GPUs.

See [Other parallelism patterns](../../network/exposed-communication.md#other-parallelism-patterns) for how much of TP's communication overlaps with the compute, which none of its forward all-reduces can, and how much it slows a training step down.

TP can be combined with other parallelization methods.

Alternative names:
- DeepSpeed calls it [tensor slicing](https://www.deepspeed.ai/tutorials/large-models-w-deepspeed/)

Implementations:
- [Megatron-LM](https://github.com/NVIDIA/Megatron-LM) has an internal implementation, as it's very model-specific
- [PyTorch](https://docs.pytorch.org/docs/stable/distributed.tensor.parallel.html)
- [SageMaker](https://arxiv.org/abs/2111.05972) - this is a proprietary solution that can only be used on AWS.
- [OSLO](https://github.com/eleutherAI/Oslo) has the tensor parallelism implementation based on the Transformers.
- [nanotron](https://github.com/huggingface/nanotron)
- [torchtitan](https://github.com/pytorch/torchtitan)


### Async TP

One of the deficiencies of TP is that it's difficult to overlap its comms with compute. PyTorch is proposing to overcome this with [Async-TP](https://discuss.pytorch.org/t/distributed-w-torchtitan-introducing-async-tensor-parallelism-in-pytorch/209487) which decomposes the dependent sequence of all-gather + matmul into series of cudaMemcpyAsync calls and smaller partial matmuls - and it does it automatically for you using `torch.compile`!

- [Megatron-LM](https://github.com/NVIDIA/Megatron-LM) has it implemented as well via`--tp-comm-overlap`.


### Related reading

- [Tensor Parallelism and Sequence Parallelism: Detailed Analysis](https://insujang.github.io/2024-01-11/tensor-parallelism-and-sequence-parallelism-detailed-analysis/#sequence-parallelism)

## Sequence Parallelism

ML tasks, such as DNA sequencing, may require training with very long sequence lengths (e.g. 256Ki), and even normal LLMs could be trained on sequences of 10k and longer.

Self-Attention, which is a key component of Transformers, has quadratic compute complexity with respect to sequence length for standard dense attention. Kernels that materialize the full sequence-by-sequence attention matrix also require quadratic temporary memory. Memory-efficient kernels such as [FlashAttention](https://arxiv.org/abs/2205.14135) avoid storing that matrix and keep attention memory linear in sequence length without removing the quadratic compute.

At sufficiently long sequence lengths, even a batch size of 1 may not fit on a single GPU, so sequence parallelism partitions work along the sequence dimension. This increases the supported sequence length, but does not make it unlimited: the practical limit still depends on aggregate accelerator memory, compute time, communication overhead, and kernel constraints.

As this type of parallelism is orthogonal to the other parallelization types described in this document, it can be combined with any of them, leading to 4D, ZeRO-DP+SP and other combinations.

### DeepSpeed-Ulysses SP

Paper: [DeepSpeed Ulysses: System Optimizations for Enabling Training of Extreme Long Sequence Transformer Models](https://arxiv.org/abs/2309.14509)

In this implementation 2 elements are sharded:
1. The multiple-head attention weights are split across the participating GPUs so that each GPU has a few sub-heads only. This is done when the model is created/loaded. This is somewhat similar to [Tensor Parallelism](#tensor-parallelism).
2. During training each input sequence is partitioned into chunks and each chunk is sent to one of the GPUs, which reminds us of ZeRO-3 sharding, except instead of weights the inputs are sharded.

During compute each sequence chunk is projected onto QKV and then gathered to the full sequence QKV on each device, computed on each device only for the subheads it owns and then gathered again into the full attention output for the MLP block.

![deepspeed-ulysses sp](images/deepspeed-ulysses.png)

[source](https://github.com/deepspeedai/DeepSpeed/tree/master/blogs/deepspeed-ulysses)

On the diagram:
1. Input sequences N are partitioned across P available devices.
2. Each local N/P partition of the input sequence is projected into queries (Q), keys (K) and values (V) embeddings.
3. Next, local QKV embeddings are gathered into global QKV through highly optimized all-to-all collectives between participating compute devices.
4. Then the attention computation per head is performed:

![math](images/deepspeed-ulysses-math.png)

5. At the end another all-to-all collective transforms output context tensor of attention computation to sequence (N/P) parallel for subsequent operators (MLP MatMul, layer norm, etc.) in the remaining modules of transformer layer block.

Example: Let's consider seqlen=8Ki, num_heads=128 and a single node of num_gpus=8

1. each GPU gets a 1Ki-long chunk of the original sequence (`8Ki/8`)
2. each GPU gets assigned 16 sub-heads (`128/8`)
3. a. on gpu0 before `forward` the original sequence is gathered back into 8Ki tokens
   b. the attention computation is done on the first 16 sub-heads

The same logic is performed on the remaining 7 GPUs, each computing 8Ki attention over its 16 sub-heads

You can read the specifics of the very efficient comms [here](https://github.com/deepspeedai/DeepSpeed/tree/master/blogs/deepspeed-ulysses#significant-communication-volume-reduction).

DeepSpeed-Ulysses keeps communication volume consistent by increasing GPUs proportional to message size or sequence length.

See [Other parallelism patterns](../../network/exposed-communication.md#other-parallelism-patterns) for how much DeepSpeed-Ulysses's all-to-alls slow a training step down, and why none of them can overlap with the compute.

### Arctic Long Sequence Training

Arctic Long Sequence Training ports [DeepSpeed-Ulysses](#deepspeed-ulysses-sp) to HuggingFace Transformers, while updating it to work with modern attention head mechanisms and extends it further to enable a much longer sequence length support (or batch size) by tiling compute and offloading the activation checkpoints. The integration guide is [here](https://www.deepspeed.ai/tutorials/ulysses-alst-sequence-parallelism/).

- paper: https://arxiv.org/abs/2506.13996
- implementation and integration: [ArcticTraining](https://github.com/snowflakedb/ArcticTraining/tree/main/projects/sequence-parallelism) and [Axolotl](https://github.com/axolotl-ai-cloud/axolotl)

### DeepSpeed Ulysses-Offload (FPDT)

Paper: [Training Ultra Long Context Language Model with Fully Pipelined Distributed Transformer](https://arxiv.org/abs/2408.16978)

Fully Pipelined Distributed Transformer (FPDT) extends [DeepSpeed-Ulysses](#deepspeed-ulysses-sp) by splitting each GPU's share of the sequence into chunks, computing the attention one chunk at a time with online softmax, and moving the chunks not needed yet to CPU memory, with a double buffer that overlaps the offloading and fetching with the attention compute. Its paper reports training an 8B Llama with 2M-token sequences on 4 GPUs at over 55% MFU. It ships in DeepSpeed as [Ulysses-Offload](https://www.deepspeed.ai/tutorials/ulysses-offload/). The CPU transfers cost speed, as [UPipe](#upipe-untied-ulysses)'s paper measured.

### UPipe (Untied Ulysses)

Paper: [Untied Ulysses: Memory-Efficient Context Parallelism via Headwise Chunking](https://arxiv.org/abs/2602.21196)

DeepSpeed-Ulysses peaks in memory when each GPU holds the queries, keys and values of all its attention heads together with their all-to-all buffers. UPipe runs the attention in stages of a few heads at a time instead, so each stage needs those tensors only for its own heads, and with grouped-query attention it processes the heads out of order so that each key and value head is sent only once. Its paper reports up to 87.5% less intermediate memory in the attention of a 32B model, at the training speed of earlier context-parallel techniques, and Llama-3-8B training with 5M-token sequences on one 8x H100 node, 25% longer than earlier techniques reached on the same node. It chunks along the heads where FPDT chunks along the sequence, so the two are complementary, and it tiles the MLP as ALST does. [code](https://github.com/ghadiaravi13/Untied-Ulysses)

### Colossal-AI's SP

Paper: [Sequence parallelism: Long sequence training from system perspective](https://arxiv.org/abs/2105.13120)

Colossal-AI's SP implementation uses ring self-attention, a ring-like communication collective in which query projections are local whereas key and values projections are transmitted in a ring-style to compute global attention, resulting in communication complexity linear in message size, M.

### Megatron-LM's SP

Paper: [Reducing Activation Recomputation in Large Transformer Models](https://arxiv.org/abs/2205.05198)

Megatron-LM's SP is tightly integrated with its TP. Unlike the other SPs in this section, it shards only the parts of a transformer layer that [TP](#tensor-parallelism) leaves replicated, and only over the TP group.

Under TP, the activations inside the attention and MLP blocks are sharded, but every GPU of the group stores the full inputs of these blocks and runs the LayerNorms and the dropouts after the attention and MLP blocks on the whole sequence. These regions need little compute but a lot of activation memory, and they're independent along the sequence, so with a TP size of `t`, SP keeps and processes only `1/t` of the sequence in them on each GPU.

SP replaces TP's all-reduces with the paper's `g` and `ḡ` operations, drawn in its Figure 5. In forward, `g` all-gathers the sequence-sharded LayerNorm output before each attention or MLP block's first matmul, and `ḡ` reduce-scatters the partial outputs of its last matmul back along the sequence. In backward, `g` reduce-scatters and `ḡ` all-gathers. A layer's 4 all-reduces in forward and backward become 4 all-gathers and 4 reduce-scatters, and as a ring all-reduce is a [reduce-scatter](../../network/comms.md#reduce-scatter) followed by an all-gather, these move the same data. As the [DeepSpeed-Ulysses](#deepspeed-ulysses-sp) paper points out, Megatron-LM SP's per-link communication volume grows linearly with message size `M` rather than falling as the TP group grows.

To avoid storing the whole LayerNorm output for backward, each GPU keeps only its share of the sequence and all-gathers it again in backward. This extra all-gather is communication that TP alone doesn't do, and the paper overlaps it with the computation of the gradients with respect to that output to reduce its overhead.

With sizes in bytes for 16-bit activations, the paper gives the activation memory per layer as `sbh(10 + 24/t + 5as/(ht))` with TP (its Equation 2) and `sbh(10/t + 24/t + 5as/(ht)) = (sbh/t)(34 + 5as/h)` with TP and SP (Equation 4), where `s` is the sequence length, `b` the micro-batch size, `h` the hidden size, `a` the number of attention heads and `t` the TP size. SP thus divides the replicated `10sbh` term by `t` as well, so all of a layer's activations are split `t` ways.

Megatron-LM turns it on with `--sequence-parallel`, and turns it off, with a warning, when the TP size is 1.

For one layer of its 22B model on 8 A100 GPUs, the paper measured forward and backward together at 19.0ms with SP and 19.6ms without. It attributes the gain to the LayerNorms and dropouts processing `1/t` of the data, partly offset by all-gather plus reduce-scatter running slower than all-reduce for the same data, and calls it secondary to the memory saving.

See [Other parallelism patterns](../../network/exposed-communication.md#other-parallelism-patterns) for how much of the communication of Megatron-LM's TP with SP overlaps with the compute, and how much it slows a training step down, next to TP alone.

### Ring Attention with Blockwise Transformers

Paper: [Ring Attention with Blockwise Transformers for Near-Infinite Context](https://arxiv.org/abs/2310.01889)

Also known as Ring Self-Attention (RSA), the name coined in the [Colossal-AI's SP](#colossal-ais-sp) paper that proposed the same ring-style passing of keys and values while the queries stay local. Both names are in common use, so [DistFlashAttn](#distflashattn)'s comparison against Ring Self-Attention refers to this technique.

1. Tensors are sharded along the sequence dimension throughout: (`seq_len // N, d_model`)-shaped
2. In the attention layers, every GPU starts by computing the part of the attention scores they are able to w/ their available shards.
3. Simultaneously, the keys and values from other sequence chunks are communicated around.
4. Once the keys/values from another chunk are available, each GPU continues on with their attention computation using the key/value tensors from this new segment of the sequence
5. Continue until attention computation is complete.

See [Other parallelism patterns](../../network/exposed-communication.md#other-parallelism-patterns) for how much of the ring's sending of keys and values overlaps with the attention's compute, and how that grows with the sequence length.

SP Implementations:
- [Megatron-LM](https://github.com/NVIDIA/Megatron-LM)
- [DeepSpeed](https://github.com/deepspeedai/DeepSpeed)
- [Colossal-AI](https://colossalai.org/)
- [torchtitan](https://github.com/pytorch/torchtitan)

PyTorch is also working on this feature and calling it Context Parallel (CP).

### DistFlashAttn

[DISTFLASHATTN: Distributed Memory-efficient Attention for Long-context LLMs Training](https://arxiv.org/abs/2310.03294) is reported to be many times faster than Ring Self-Attention, because it load balances the KVQ per token computation between the workers while performing Sequence Parallelism.

![distflashattn](images/dist-flash-attn.png)

### USP (Unified Sequence Parallelism)

Paper: [USP: A Unified Sequence Parallelism Approach for Long Context Generative AI](https://arxiv.org/abs/2405.07719)

USP combines [DeepSpeed-Ulysses](#deepspeed-ulysses-sp) and [Ring Attention](#ring-attention-with-blockwise-transformers) in 2 dimensions: Ulysses's all-to-alls run within a node, over NVLink, and the ring runs across nodes. That also lifts Ulysses's limit of at most as many GPUs as the model has attention heads, which for Llama-3-8B, with 8 key-value heads, is 8. Its paper reports 47% MFU training Llama-3-8B with 208K-token sequences on 2 nodes of 8x A800. Its [implementation](https://github.com/feifeibear/long-context-attention) is used for training, e.g. by NVIDIA's [LongVILA](https://github.com/NVlabs/VILA/blob/main/LongVILA.md), and for inference, e.g. by [xDiT](https://github.com/xdit-project/xDiT), which runs diffusion transformers across GPUs.

### LoongTrain

Paper: [LoongTrain: Efficient Training of Long-Sequence LLMs with Head-Context Parallelism](https://arxiv.org/abs/2406.18485)

LoongTrain's 2D-Attention likewise splits the sequence-parallel GPUs into a head-parallel dimension, which works like Ulysses, and a context-parallel dimension, which works like Ring Attention. Its Double-Ring-Attention splits the ring into inner rings so that the peer-to-peer transfers use all of the node's NICs at once. Its paper reports up to 2.88x the MFU of DeepSpeed-Ulysses and Megatron's context parallelism. It is implemented in [InternEvo](https://github.com/InternLM/InternEvo).

### Related reading

- [Tensor Parallelism and Sequence Parallelism: Detailed Analysis](https://insujang.github.io/2024-01-11/tensor-parallelism-and-sequence-parallelism-detailed-analysis/#sequence-parallelism)


## TP+SP

TP can be combined with SP in the same process group to cut the activation memory by the TP size, as explained in [Reducing Activation Recomputation in Large Transformer Models](https://arxiv.org/abs/2205.05198) and in [Megatron-LM's SP](#megatron-lms-sp). Within each transformer layer, TP shards the attention and MLP blocks, while SP shards the LayerNorm and dropout regions along the sequence dimension.



## DP+PP

The following diagram from the DeepSpeed [pipeline tutorial](https://www.deepspeed.ai/tutorials/pipeline/) demonstrates how one combines DP with PP.

![dp-pp-2d](images/parallelism-zero-dp-pp.png)

Here it's important to see how DP rank 0 doesn't see GPU2 and DP rank 1 doesn't see GPU3. To DP there is just GPUs 0 and 1 where it feeds data as if there were just 2 GPUs. GPU0 "secretly" offloads some of its load to GPU2 using PP. And GPU1 does the same by enlisting GPU3 to its aid.

Since each dimension requires at least 2 GPUs, here you'd need at least 4 GPUs.

Implementations:
- [DeepSpeed](https://github.com/deepspeedai/DeepSpeed)
- [Megatron-LM](https://github.com/NVIDIA/Megatron-LM)
- [SageMaker](https://arxiv.org/abs/2111.05972)
- [OSLO](https://github.com/eleutherAI/Oslo)
- [nanotron](https://github.com/huggingface/nanotron)
- [torchtitan](https://github.com/pytorch/torchtitan)



## DP+PP+TP

To get an even more efficient training a 3D parallelism is used where PP is combined with TP and DP. This can be seen in the following diagram.

![dp-pp-tp-3d](images/parallelism-deepspeed-3d.png)

This diagram is from a blog post [3D parallelism: Scaling to trillion-parameter models](https://www.microsoft.com/en-us/research/blog/deepspeed-extreme-scale-model-training-for-everyone/), which is a good read as well.

Since each dimension requires at least 2 GPUs, here you'd need at least 8 GPUs.

Implementations:
- [DeepSpeed](https://github.com/deepspeedai/DeepSpeed) - DeepSpeed also includes an even more efficient DP, which they call ZeRO-DP.
- [Megatron-LM](https://github.com/NVIDIA/Megatron-LM)
- [SageMaker](https://arxiv.org/abs/2111.05972)
- [OSLO](https://github.com/eleutherAI/Oslo)
- [nanotron](https://github.com/huggingface/nanotron)
- [torchtitan](https://github.com/pytorch/torchtitan)


## ZeRO DP+PP+TP

One of the main features of DeepSpeed is ZeRO, which is a super-scalable extension of DP. It has already been discussed in [ZeRO Data Parallelism](#zero-data-parallelism). Normally it's a standalone feature that doesn't require PP or TP. But it can be combined with PP and TP.

When ZeRO-DP is combined with PP (and optionally TP) it typically enables only ZeRO stage 1 (optimizer sharding).

While it's theoretically possible to use ZeRO stage 2 (gradient sharding) with Pipeline Parallelism, it will have bad performance impacts. There would need to be an additional reduce-scatter collective for every micro-batch to aggregate the gradients before sharding, which adds a potentially significant communication overhead. By nature of Pipeline Parallelism, small micro-batches are used and instead the focus is on trying to balance arithmetic intensity (micro-batch size) with minimizing the Pipeline bubble (number of micro-batches). Therefore those communication costs are going to hurt.

In addition, there are already fewer layers than normal due to PP and so the memory savings won't be huge. PP already reduces gradient size by ``1/PP``, and so gradient sharding savings on top of that are less significant than pure DP.

ZeRO stage 3 is not a good choice either for the same reason - more inter-node communications required.

And since we have ZeRO, the other benefit is ZeRO-Offload. Since this is stage 1 optimizer states can be offloaded to CPU.

Implementations:
- [Megatron-DeepSpeed](https://github.com/deepspeedai/Megatron-DeepSpeed) and [Megatron-DeepSpeed from BigScience](https://github.com/bigscience-workshop/Megatron-DeepSpeed), which is the fork of the former repo.
- [OSLO](https://github.com/eleutherAI/Oslo)
- [torchtitan](https://github.com/pytorch/torchtitan)

Important papers:

- [Using DeepSpeed and Megatron to Train Megatron-Turing NLG 530B, A Large-Scale Generative Language Model](
https://arxiv.org/abs/2201.11990)



## Expert Parallelism

When Mixture-Of-Experts (MoE) is used (in particular during inference) one could give each expert its own accelerator (or a few if one isn't enough), which is referred to as Expert Parallelism (EP). This adds another dimension for parallelization and can significantly speed things up for large batches that are likely to hit all of the experts. Instead of communicating model weights, in EP tokens are being communicated instead. EP leads to a more efficient compute as matrix multiplication then deal with bigger inputs.

See [Expert parallelism's exposed communication](../../network/exposed-communication.md#expert-parallelisms-exposed-communication) for how much EP's all-to-alls slow a training step down within a node and across nodes, and how much of them overlaps with the compute once the tokens are split into 2 micro-batches.

For detailed explanations please see:
- [DeepSpeed-MoE: Advancing Mixture-of-Experts Inference and Training to Power Next-Generation AI Scale](https://arxiv.org/abs/2201.05596)
- [Mixture of Experts Explained](https://huggingface.co/blog/moe#parallelism)

### Expert-parallel communication libraries

The plain way to move the tokens between the GPUs in EP is NCCL's `all_to_all`, which Megatron-LM's `alltoall` token dispatcher uses, and which every framework supports. These notable libraries are written for MoE's dispatch and combine instead, and most training and inference frameworks can use one of them in its place:

- [DeepEP](https://github.com/deepseek-ai/DeepEP) - DeepSeek's library, which Megatron-Core, SGLang and vLLM can use: high-throughput kernels for training and prefill, and low-latency kernels for decoding.
- [Hybrid-EP](https://developer.nvidia.com/blog/optimizing-communication-for-mixture-of-experts-training-with-hybrid-expert-parallel/) - NVIDIA's, a backend of Megatron-Core's flex dispatcher, for H100, B200 and multi-node NVLink racks such as GB200 NVL72.
- [NCCL EP](https://github.com/NVIDIA/nccl/tree/master/contrib/nccl_ep) - NCCL's own experimental dispatch and combine, with a low-latency and a high-throughput mode.
- [UCCL-EP](https://github.com/uccl-project/uccl/tree/main/ep) - DeepEP's interface on hardware DeepEP doesn't support, such as AWS EFA and Broadcom NICs and AMD GPUs.
- TensorRT-LLM's [one-sided NVLink all-to-all](https://nvidia.github.io/TensorRT-LLM/blogs/tech_blog/blog18_Optimizing_MoE_Communication_with_One_Sided_AlltoAll_Over_NVLink.html), also in FlashInfer - for inference within one NVLink domain, up to a GB200 NVL72 rack.
- [Mixture-of-Kittens](https://github.com/cursor/mixture-of-kittens) - Cursor's MoE training kernel for GB200 and GB300 NVL72 racks, which fuses dispatch, the experts and combine into one kernel, in BF16 or MXFP8.
- [Tutel](https://github.com/microsoft/tutel) - Microsoft's MoE library, with a hierarchical all-to-all that exchanges within each node before across nodes.
- [COMET](https://arxiv.org/abs/2502.19811) - ByteDance's research system that fuses the dispatch and combine into the expert compute.

How each of them exposes less communication than the plain `all_to_all` is in [Optimized expert parallelism](../../network/exposed-communication.md#optimized-expert-parallelism).

## Other parallelism approaches

### FlexFlow

[FlexFlow](https://github.com/flexflow/flexflow-train) also solves the parallelization problem in a slightly different approach.

Paper: ["Beyond Data and Model Parallelism for Deep Neural Networks" by Zhihao Jia, Matei Zaharia, Alex Aiken](https://arxiv.org/abs/1807.05358)

It performs a sort of 4D Parallelism over Sample-Operator-Attribute-Parameter.

1. Sample = Data Parallelism (sample-wise parallel)
2. Operator = Parallelize a single operation into several sub-operations
3. Attribute = Data Parallelism (length-wise parallel)
4. Parameter = Model Parallelism (regardless of dimension - horizontal or vertical)

Examples:
* Sample

Let's take 10 batches of sequence length 512. If we parallelize them by sample dimension into 2 devices, we get 10 x 512 which becomes be 5 x 2 x 512.

* Operator

Layer normalization requires the mean and variance, so standard deviation and mean aren't independent operations. For an illustrative operator decomposition across 2 devices (cuda:0, cuda:1), first copy the input data to both devices, then let cuda:0 reduce `sum(x)` while cuda:1 reduces `sum(x*x)`. The results can be combined as `mean = E[x]` and `variance = E[x*x] - E[x]**2`. This direct moment formula can lose numerical precision, so production implementations typically use a stable reduction algorithm instead. See the PyTorch [`torch.std_mean` documentation](https://docs.pytorch.org/docs/stable/generated/torch.std_mean.html).

* Attribute

We have 10 batches of 512 length. If we parallelize them by attribute dimension into 2 devices, 10 x 512 will be 10 x 2 x 256.

* Parameter

It is similar with tensor model parallelism or naive layer-wise model parallelism.

![flex-flow-soap](images/parallelism-flexflow.jpeg)

The significance of this framework is that it takes resources like (1) GPU/TPU/CPU vs. (2) RAM/DRAM vs. (3) fast-intra-connect/slow-inter-connect and it automatically optimizes all these  algorithmically deciding which parallelisation to use where.

One very important aspect is that FlexFlow is designed for optimizing DNN parallelizations for models with static and fixed workloads, since models with dynamic behavior may prefer different parallelization strategies across iterations.

So the promise is very attractive - it runs a 30min simulation on the cluster of choice and it comes up with the best strategy to utilise this specific environment. If you add/remove/replace any parts it'll run and re-optimize the plan for that. And then you can train. A different setup will have its own custom optimization.


## Parallelism network collectives

As intra- and inter-node speeds have an order of magnitude difference, it's crucial to choose different parallelization techniques for intra- and inter-node crossing. e.g. TP should stay inside the fastest, lowest-latency domain because of its massive synchronization requirements - traditionally that means within the node, but on rack-scale systems like NVL72 that domain spans many nodes (called supernode), so the real rule is to keep TP inside the scale-up fabric and to cross into the slower scale-out network only when measurement says you can afford it or capacity leaves no choice. Moreover, some accelerators, like the recent AMD MI3\*\* series have a very slow GPU-to-GPU connectivity which again impacts how parallelism is done for the best performance.

Here is a useful tidbit: the all-reduce collective can be decomposed into two separate phases: reduce-scatter and all-gather.

![all-reduce = reduce-scatter and all-gather](images/all-reduce-reduce-scatter-all-gather.png)
([source](https://engineering.fb.com/2021/07/15/open-source/fsdp/attachment/fsdp-graph-2a/))

Here is how much data each rank sends for each parallelism, per optimizer step for the data-parallel patterns and per layer for the model-parallel ones. A ring all-gather, reduce-scatter or all-to-all over `n` ranks sends `(n-1)/n` of its payload out of each rank. An all-reduce is a reduce-scatter followed by an all-gather, so it sends `2*(n-1)/n` of it, and an all-reduce of bf16 gradients sends each 2-byte element twice. The tables leave out the `(n-1)/n`: multiply by it for a group of `n` ranks, e.g. by 7/8 for 8 ranks.

The data-parallel patterns send the model's weights or gradients, so the Sent columns are in bytes per parameter in bf16, with `G` micro-batches per optimizer step:

| Pattern                                 | Forward            | Backward                                     | After the<br>optimizer<br>step | Sent,<br>`G`=1 | Sent,<br>`G`<br>micro-batches |
| :-------------------------------------- | :----------------- | :------------------------------------------- | :----------------------------- | -------------: | ----------------------------: |
| DDP                                     | none               | all-reduce gradients                         | none                           |              4 |                             4 |
| ZeRO-1 (DeepSpeed)                      | none               | all-reduce gradients                         | all-gather weights             |              6 |                             6 |
| ZeRO-2 (DeepSpeed)                      | none               | all-reduce gradients                         | all-gather weights             |              6 |                       `4*G+2` |
| ZeRO-3 (DeepSpeed), FSDP2 (ZeRO-3 mode) | all-gather weights | all-gather weights, reduce-scatter gradients | none                           |              6 |                         `6*G` |
| FSDP2 (ZeRO-2 mode)                     | all-gather weights | reduce-scatter gradients                     | none                           |              4 |                         `4*G` |

Notes:

- FSDP2 (ZeRO-3 mode) is FSDP2 with its default `reshard_after_forward=True`, the counterpart of FSDP1's `ShardingStrategy.FULL_SHARD`: each layer frees its gathered weights after its forward, and backward all-gathers them again. FSDP2 (ZeRO-2 mode) is FSDP2 with `reshard_after_forward=False`, the counterpart of FSDP1's `ShardingStrategy.SHARD_GRAD_OP`: each layer keeps its gathered weights from its forward until its backward, so backward doesn't all-gather them again, and by the end of forward every rank holds all the weights.
- DDP's 4 holds for any `G` with `no_sync()` on all the micro-batches but the last, as HF Trainer and Accelerate run it.
- With their default settings, DeepSpeed's ZeRO-1 and ZeRO-2 all-reduce the gradients and each rank keeps its partition of the result, even though one of those defaults is named `reduce_scatter: true`. The reduce-scatter that the [ZeRO paper](https://arxiv.org/abs/1910.02054) describes would make both 4.
- ZeRO-1 reduces only in the last micro-batch's backward and ZeRO-2 in each one's, while ZeRO-3 and FSDP2 gather the weights anew in each micro-batch.
- Gradients reduced in fp32 double the bytes of the gradient reductions.

The model-parallel patterns send activations, so the payload is in `A` = `micro_batch_size * seqlen * hidden_size * 2` bytes, where `seqlen` is the full sequence length under TP, Megatron-LM SP, EP and PP, and the rank's share of it, `seqlen/sp` or `seqlen/cp`, under Ulysses and CP. The counts are with full [activation checkpointing](../performance/README.md#gradient-checkpointing), which training on long sequences needs to fit in memory: each layer's backward starts by running its forward again, and the forward's collectives with it:

| Pattern                | Forward                                           | Backward,<br>with its forward recomputed                                                         | `A`s sent<br>per layer         |
| :--------------------- | :------------------------------------------------ | :----------------------------------------------------------------------------------------------- | -----------------------------: |
| TP (Megatron-LM)       | 2 all-reduces                                     | the forward's 2 all-reduces again, then 2 all-reduces                                            |                             12 |
| SP (Megatron-LM)       | 2 all-gathers, 2 reduce-scatters                  | the forward's 2 all-gathers and 2 reduce-scatters again, then 4 all-gathers, 2 reduce-scatters   |                             14 |
| SP (DeepSpeed-Ulysses) | 4 all-to-alls: q, k, v and attention's output     | the forward's 4 all-to-alls again, then 4 all-to-alls                                            |                             12 |
| CP (ring attention)    | k and v, `cp-1` times                             | k and v, `cp-1` times for the forward again, then `cp-1` times, and their gradients, `cp` times  |                       `8*cp-6` |
| EP                     | 2 all-to-alls per MoE layer: dispatch and combine | the forward's 2 all-to-alls per MoE layer again, then 2 all-to-alls per MoE layer                |                      `6*top_k` |
| PP                     | 1 send per stage boundary                         | 1 send per stage boundary                                                                        | 2 per boundary per micro-batch |

Notes:

- Without activation checkpointing the backward doesn't run the forward again, and sends what the Forward column sends once less: 8 `A`s per layer for TP and Ulysses, 10 for Megatron-LM SP, `6*cp-4` for CP and `4*top_k` for EP. PP sends the same either way, as each stage keeps the activations it received and recomputes from them.
- Activation checkpointing doesn't change the data-parallel table: ZeRO-3 and FSDP2 (ZeRO-3 mode) recompute each layer with the weights they gather for its backward anyway, and FSDP2 (ZeRO-2 mode) with the ones it kept from the forward.
- Megatron-LM SP's 2 extra all-gathers in backward gather again the LayerNorm output it keeps only a share of, as [Megatron-LM's SP](#megatron-lms-sp) explains.
- With grouped-query attention, k and v are smaller than `A` by the ratio of key-value heads to query heads, which makes Ulysses and CP send less.
- CP's gradients of k and v take one more step than k and v, back to the rank that holds them.
- EP's count is for each token routed to `top_k` experts, with the tokens spread evenly over the experts.
- PP's count is per stage boundary per micro-batch, not per layer: a pipeline of `pp` ranks with `v` virtual stages each has `pp*v-1` boundaries.

It's possible that you will find different implementations that may use different communication patterns.

How much these collectives slow a training step down depends on how much of them overlaps with the compute: [Exposed Communication by Parallelism Pattern](../../network/exposed-communication.md) measures it for DDP, ZeRO-1 to ZeRO-3, FSDP2, TP, Megatron-LM's SP, DeepSpeed-Ulysses, ring attention, EP and PP.


## Inter-node speed requirements to use ZeRO

The ZeRO scalability protocol, be it DeepSpeed ZeRO or PyTorch FSDP, requires a lot more inter-node traffic than TP+PP+DP solutions, and sometimes it can't take advantage of the faster intra-node connectivity, and therefore if your inter-node network is slow your expensive GPUs might be massively bottlenecked by the comms.

The ZeRO protocol partially overlaps comms with compute, so ideally you want to get close to `comms_time <= compute_time`. The overlap is not perfect, so there will be always some network bottleneck, but we want to make sure that `comms_time` is not much larger than `compute_time`.

In ZeRO-3, we have `all_gather` on weights in `forward`, then `all_gather` on weights in `backward`, last is `reduce_scatter` on gradients in backward. In total there are 3 global collective calls each sending a model size multiplied by how many bytes per parameter are used. e.g. a 10B param model in bf16 under ZeRO-3 will need to send `10*2*3` = 60GB of data.

In comparison [DistributedDataParallel](https://docs.pytorch.org/docs/stable/generated/torch.nn.parallel.DistributedDataParallel.html) (DDP) uses a single `all_reduce` call, but which requires 2x data transmission, and so a 10B param model in bf16 under DDP will need to send `10*2*2` = 40GB of data.

ZeRO-1 which only shards the optimiser states, like DDP, will too need to transmit 40GB of data (one `all_gather` and one `reduce_scatter`.)

Here is how to calculate time in seconds for communication and compute:

- `comms_time = comms_multiplier * n_bytes * model_size_in_B / inter-node-throughput_in_GBps`
- `compute_time = n_passes * n_bytes * model_size_in_B * seqlen * global_batch_size / (total_gpus * 1e3 * tflops_wo_comms)`

The compute time formula is a rough estimate which works for any Transformer-block based model. It ignores any small computations and includes only the massive `matmul`s.

The comms time formula is also a first-order estimate. `comms_multiplier` is the sum of the [busbw correction factors](https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md#bandwidth) of the collectives performed in a single step - `2(n-1)/n` for `all_reduce` and `(n-1)/n` each for `all_gather` and `reduce_scatter`, where `n` is the number of ranks - which is where DDP's 2 and ZeRO-3's 3 come from. It drops the `(n-1)/n` part, which is a good approximation for a large number of ranks (0.998 at the 512 ranks used below), but too optimistic for a small one (0.875 at 8 ranks). And the throughput you plug in has to be the measured `busbw` rather than `algbw`, since `algbw` shrinks as ranks are added - though even `busbw` can vary somewhat between collectives at the same payload, because NCCL may pick a different algorithm or protocol for each.

As an experiment let's use the data points from [IDEFICS-80B](https://huggingface.co/HuggingFaceM4/idefics-80b/) training.

When we trained IDEFICS-80B with a 340Gbps EFA we were getting only 90TFLOPS w/ DeepSpeed ZeRO-3 on A100s as compared to 150+TFLOPS one was getting with Megatron's TP+PP+DP. and moreover a big chunk of the model was frozen as were building a new models based on one language and one vision model. So our multiplier was less than 3. On the other hand we were using activation recomputation to save memory, so this is an additional transmission of all model weights and to top it all off since nccl wasn't supporting proper half-precision reduction we used fp32 for gradient reductions, so really our multiplier wasn't 3 but more like 4.5.

Values used for IDEFICS-80B training:
- `model_size_in_B` = `80`
- `n_bytes` = `2` in case of bf16 which is 2 bytes
- `comms_multiplier` = `3` in the case of ZeRO-3/FSDP (1x reduce_scatter + 2x all_gather (fwd + bwd)) and 2 in case of ZeRO-1 (1x reduce_scatter + 1x all_gather),
- additionally, in the case of IDEFICS-80B we decided to [reduce grads in fp32](../dtype.md#when-to-use-fp32-accumulators) to minimize NCCL accumulation loss, so we actually had `comms_multiplier*n_bytes=3*2+2=4*2` for the additional 2 bytes but since half the model was frozen only about half of gradients were sent, so we still have the multiplier of 3.
- `n_passes` = `4` with activation recomputation, or `3` w/o it. The model has to do only 1x compute per `forward` and 2x per `backward` (since the grads are calculated twice - once wrt inputs and once wrt weights). And with activation recomputation one more `forward` is done.
- `total_gpus` = `512`
- `global_batch_size` = `3584`
- `seqlen` = `1024`
- `inter-node-throughput_in_GBps` = 42.5 (340Gbps) (AWS EFA v1)
-`tflops_wo_comms` is the tflops w/o the communication overhead. Not theoretical peak as that is unachievable, but perhaps ~80% in the case of A100@BF16 - so `312*0.8=~250` TFLOPS (rounded up).

We derived 340Gbps inter-node network throughput using `all_reduce_bench.py` with a payload of 4GiB (now renamed to [torch-dist-bench.py](../../network/benchmarks/torch-dist-bench.py) ). In the case of IDEFICS-80B we had 80 layers, so approximately each layer was 1B params large. Which means that each layer was sending 2GB of data for bf16 tensors and 4GB of data with fp32 tensors, which matches the network benchmark. If you were to have a much smaller layer size, I'd recommend adapting the benchmark to that size. For example, if your layer size was only 100M param large, then your payload would be 0.2GB for bf16 tensors. As this is an order of magnitude smaller, the network is likely to give you a lower bandwidth, and you should use that in your calculations.

footnote: if parts of your model are frozen, then there will be less data sent in syncing the gradients. in IDEFICS we had more than half of the model frozen, so when grads were reduced we only had about half the traffic.

Which gives us:

- comms = `3 * 2 * 80 / 42.5` = 11 sec
- compute = `4 * 2 * 80 * 1024 * 3584 / (512 * 1e3 * 250)` = 18 sec

If we check against our IDEFICS-80B logs, we see that each iteration took about 49 seconds.

So the good news is that the math checks out as comms + compute are in the ballpark of the measured time.

We can do another sanity check by feeding the compute formulae 90TFLOPS that we logged, in which case:

- compute = `4 * 2 * 80 * 1024 * 3584 / (512 * 1e3 * 90)` = 51 sec

and so 49 and 51 secs are pretty close. Except this tells us nothing since the logged TFLOPS were calculated using this formula, so, of course, it should match.

What I'd expect in the best case is where I have used close to theoretical peak TFLOPS in the formula and received the compute estimate to be about the same as the actual compute time measured on the system. Remember that since comms are interleaved with compute, when we measure `forward`+`backward` wallclock time it includes comms in it.

What's the conclusion? I'd say more investigation is needed as clearly there are additional hidden bottlenecks here. I no longer have access to this setup to investigate, so I will repeat this exercise afresh when I train another largish model and share the updated math with you. But this workout should give you a feeling for what's going on behind the scenes and how all these numbers work together.

Also this discussion didn't include into the math gradient accumulation steps (GAS). In the case of IDEFICS-80B it wasn't used. If GAS>1 the theoretical compute time doesn't change, but comms time instead of `3*2*M/GBps` would become `GAS*3*2*M/GBps`. The weights gathering via `all_gather` for `forward` and `backward` would transpire as many times as there are gradient accumulation steps. In theory for grads it'd need to happen only once, but since there is no place to store intermediary grads of the gathered weight on each GPU it'll have to be reduced GAS times as well. This is for ZeRO-2 and ZeRO-3. For ZeRO-1 GAS>1 requires no additional comms.

We also didn't discuss the `DataLoader` as a potential bottleneck here, but we tested that it was under 1 sec, i.e. a very small overhead.

Going back to comms math, we also didn't take into an account various hardware latencies, but when dealing with a large payloads they shouldn't add up a significant additional overhead.

And now you know how long it'll take to transmit that many GBs over the network of your system. For example, if the network were to be 5x slower than the one we used for IDEFICS-80B training, that is 8.5GBps (68Gbps) then:

- comms = `3 * 2 * 80 / 8.5` = 56 sec

which would definitely be a huge bottleneck compared to the faster compute.

If the network were to be 5x faster, that is 212GBps (1700Gbps) then:

- comms = `3 * 2 * 80 / 212` = 2 sec

which would be insignificant comparatively to the compute time, especially if some of it is successfully overlapped with the compute.

Also the DeepSpeed team empirically [benchmarked a 176B model](https://github.com/deepspeedai/DeepSpeed/issues/2928#issuecomment-1463041491) on 384 V100 GPUs (24 DGX-2 nodes) and found that:

1. With 100Gbps IB, we only have under 20TFLOPS per GPU (bad)
2. With 200-400Gbps IB, we achieve reasonable TFLOPS around 30-40 per GPU (ok)
3. For 800Gbps IB, we reach 40+TFLOPS per GPU (excellent)

To remind the peak TFLOPS for NVIDIA V100 at fp16 is [125TFLOPS](https://www.nvidia.com/en-gb/data-center/tesla-v100/).

But be careful here - this benchmark is for V100s! Which is about 2-3x slower than A100, and 4-8x slower than H100 for half-precision. So the comms have to be at least 4-8x faster for H100 nodes to match the above table at half precision. For 4 8x H200 nodes, ZeRO-2, ZeRO-3 and FSDP2 were measured from 25 to 400GBps per node in [How much inter-node bandwidth training needs](../../network/README.md#how-much-inter-node-bandwidth-training-needs), and the communication each parallelism leaves exposed on 8x B200 nodes is in [Exposed Communication by Parallelism Pattern](../../network/exposed-communication.md).

footnote: the 2-3x range is because the official specs claim 3x TFLOPS increase for V100->A100, and A100->H100 each, but users benchmarking the difference report at most 2.5x improvements.

They also noticed that when training at scale, the communication overhead is more pronounced with small micro-batch size per GPU. And we may not be able to increase micro-batch size since global-batch size is often fixed to achieve good model convergence rate. This is solved by the recently introduced [ZeRO++](#zero-with-multiple-replicas).

Finally, when doing the math above you need to know the actual bandwidth you get on your setup - which changes with payload size - the larger the payload the better the bandwidth. To get this information you need to look at your `reduce_bucket_size` and `prefetch_bucket_size` settings in the DeepSpeed configuration file for reduction and prefetch correspondingly. The default is 0.5B params, which is 1GB in half-precision (0.5B x 2 bytes), or 2GB (0.5B x 4 bytes) if you use fp32 precision. So in order to measure the actual throughput you need to run an `all_reduce` benchmark with that payload and see what bandwidth gets reported. Then you can feed it to the calculations above.



## Which Strategy To Use When

Here is a very rough outline at which parallelism strategy to use when. The first on each list is typically faster.

**⇨ Single GPU**

* Model fits onto a single GPU:

    1. Normal use

* Model doesn't fit onto a single GPU:

    1. ZeRO + Offload CPU and optionally NVMe
    2. as above plus Memory Centric Tiling (see below for details) if the largest layer can't fit into a single GPU

* Largest Layer not fitting into a single GPU:

    1. ZeRO - Enable [Memory Centric Tiling](https://deepspeed.readthedocs.io/en/latest/zero3.html#memory-centric-tiling) (MCT). It allows you to run arbitrarily large layers by automatically splitting them and executing them sequentially. MCT reduces the number of parameters that are live on a GPU, but it does not affect the activation memory. As this need is very rare as of 2026-08 a manual override of `torch.nn.Linear` needs to be done by the user.

**⇨ Single Node / Multi-GPU**

* Model fits onto a single GPU:

    1. DDP - Distributed DP
    2. ZeRO - may or may not be faster depending on the situation and configuration used

* Model doesn't fit onto a single GPU:

    1. PP
    2. ZeRO
    3. TP

    With very fast intra-node connectivity of NVLINK or NVSwitch all three should be mostly on par, without these PP will be faster than TP or ZeRO. The degree of TP may also make a difference. Best to experiment to find the winner on your particular setup.

    TP is almost always used within a single node. That is TP size <= GPUs per node.

* Largest Layer not fitting into a single GPU:

    1. If not using ZeRO - must use TP, as PP alone won't be able to fit.
    2. With ZeRO see the same entry for "Single GPU" above


**⇨ Multi-Node / Multi-GPU**

* If the model fits into a single node first try [ZeRO with multiple replicas](#zero-with-multiple-replicas), because then you will be doing ZeRO over the faster intra-node connectivity, and DDP over slower inter-node

* When you have fast inter-node connectivity:

    1. ZeRO - as it requires close to no modifications to the model
    2. PP+TP+DP - less communications, but requires massive changes to the model

* when you have slow inter-node connectivity and still low on GPU memory:

    1. DP+PP+TP+ZeRO-1
