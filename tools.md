# Tools

This is an index of the tools this book provides: the benchmarks, scripts and helper libraries in this repository that you can download and use. Each entry links to the tool and to the section of the book that explains it. The tools the book only uses, e.g. `nccl-tests`, `fio` or `nvbandwidth`, are covered in the chapters that use them.

## Compute

1. [mamf-finder.py](compute/accelerator/benchmarks/mamf-finder.py) - finds the matmul TFLOPS an accelerator actually achieves, rather than its advertised TFLOPS, by searching over matmul shapes: the Maximum Achievable Matmul FLOPS (MAMF), which a short burst reaches, and the Maximum Sustainable Matmul FLOPS (MSMF), which it keeps up. See [Maximum Achievable and Sustainable Matmul FLOPS finder](compute/accelerator/benchmarks/README.md#maximum-achievable-and-sustainable-matmul-flops-finder).
2. [mamf-finder-all-gpus.py](compute/accelerator/benchmarks/mamf-finder-all-gpus.py) - measures the MAMF and MSMF of every GPU of a node, one GPU at a time, while the other GPUs run a continuous matmul, as they would in a real workload. See [Maximum Achievable and Sustainable Matmul FLOPS finder](compute/accelerator/benchmarks/README.md#maximum-achievable-and-sustainable-matmul-flops-finder).
3. [gpu-straggler-finder.py](compute/accelerator/benchmarks/gpu-straggler-finder.py) - finds a straggler: a GPU that works correctly but slower than its peers, and so slows down every GPU of a job that waits for it at each collective. See [Straggler finder](compute/accelerator/benchmarks/README.md#straggler-finder).
4. [swiglu-maf-bench.py](training/performance/benchmarks/matrix-shape/swiglu-maf-bench.py) - finds the intermediate size of a SwiGLU MLP, close to 8/3 of the hidden size, that gives the highest TFLOPS. See [SwiGLU-based MLP](training/performance/README.md#swiglu-based-mlp).
5. [torch-compile-bench.py](training/performance/benchmarks/torch-compile-bench.py) - measures how much `torch.compile` speeds up a model's step in each compile mode, and how long the first step takes, compilation included. See [torch.compile](training/performance/README.md#torchcompile).
6. [activation-memory-per-layer.py](training/performance/benchmarks/activation-memory-per-layer.py) - derives how many copies of the hidden states a model's layer makes in the forward, from which the activation memory of a layer can be estimated. See [Anatomy of Model's Memory Usage](training/performance/README.md#anatomy-of-models-memory-usage).
7. [numa-set.sh](training/performance/benchmarks/numa/numa-set.sh) and [numa-set-pynvml.py](training/performance/benchmarks/numa/numa-set-pynvml.py) - bind each process to the CPU cores of its GPU's NUMA node, with `numactl` or with `pynvml`. See [NUMA process binding](training/performance/README.md#numa-process-binding).
8. [The GPU-upgrade benchmark](insights/when-to-upgrade-gpus) - the scripts that compare the training step of two GPU generations over a sweep of sequence lengths, e.g. H200 and B200: `install.sh`, `run_sweep.sh`, `benchmark.py`, `bench_flash_attn.py`, `bench_decompose.py` and `plot_results.py`. See [Reproduce this benchmark](insights/when-to-upgrade-gpus/README.md#reproduce-this-benchmark).

## Network

1. [torch-dist-bench.py](network/benchmarks/torch-dist-bench.py) - measures the real network bandwidth and latency of `all_reduce` and the other collectives over a range of payloads, through PyTorch, the way your program calls them. [torch-dist-bench-pyxis.sbatch](network/benchmarks/torch-dist-bench-pyxis.sbatch) runs it on several nodes on a SLURM cluster with the Pyxis container plugin. See [torch-dist-bench](network/benchmarks/README.md#torch-dist-bench).
2. [comm-compute-overlap-bench.py](network/benchmarks/comm-compute-overlap-bench.py) - measures how much of a training step's communication doesn't overlap with its compute, for the data-parallel frameworks and for tensor, sequence, context, expert and pipeline parallelism, without setting up a framework or a model. [comm-compute-overlap-plot.py](network/benchmarks/comm-compute-overlap-plot.py) draws the chapter's figures from the numbers the benchmark printed. See [comm-compute-overlap-bench](network/benchmarks/README.md#comm-compute-overlap-bench) and [Exposed Communication by Parallelism Pattern](network/exposed-communication.md).
3. [torch-distributed-gpu-test.py](debug/torch-distributed-gpu-test.py) - checks that all the GPUs of all the nodes can join one job and complete an `all_reduce` and a `barrier` together, the first test to run when a multi-node job hangs or fails to start. See [How to diagnose NCCL multi-GPU and multi-node connectivity issues](network/debug/README.md#how-to-diagnose-nccl-multi-gpu-and-multi-node-connectivity-issues).
4. [all_reduce_latency_comp.py](network/benchmarks/all_reduce_latency_comp.py) - times one 4GB `all_reduce` against 1000 `all_reduce` calls of 4MB each. See [all_reduce latency comparison](network/benchmarks/README.md#all_reduce-latency-comparison).
5. [all_gather_object_vs_all_reduce.py](network/benchmarks/all_gather_object_vs_all_reduce.py) and [all_gather_object_vs_all_gather.py](network/benchmarks/all_gather_object_vs_all_gather.py) - time collecting a small value from every process with `all_gather_object` against doing the same with `all_reduce` or `all_gather`. See [all_gather_object vs all_reduce](network/benchmarks/README.md#all_gather_object-vs-all_reduce).
6. [torch-dist-mem-usage.py](training/performance/distributed/torch-dist-mem-usage.py) - shows how much GPU memory `torch.distributed` takes on each GPU. See [`torch.distributed` memory usage](training/performance/README.md#torchdistributed-memory-usage).

## Storage

1. [fio-scan](storage/fio-scan) - benchmarks a filesystem with `fio`: a read and a write benchmark on 16KiB, 1MiB and 1GiB files, and a table of their latency, bandwidth and IOPS (I/O operations per second). [fio-json-extract.py](storage/fio-json-extract.py) pulls those numbers out of `fio`'s JSON logs. See [fio](storage/README.md#fio).
2. [mmap-io-bench.py](storage/mmap-io-bench.py) - compares reading a dataset through `mmap` with sequential reads. See [mmap vs sequential dataset reads](storage/README.md#mmap-vs-sequential-dataset-reads).
3. [fs-watchdog.py](training/fault-tolerance/fs-watchdog.py) - alerts when a filesystem is close to running out of disk space or inodes, and [fs-watchdog.slurm](training/fault-tolerance/fs-watchdog.slurm) runs it on a schedule. See [Low disk space alerts](training/fault-tolerance/README.md#low-disk-space-alerts).

## Debugging

1. [NicerTrace.py](debug/NicerTrace.py) - an improved version of Python's `trace` module, which traces the lines a program runs. See [NicerTrace](debug/pytorch.md#nicertrace).
2. [underflow_overflow.py](debug/underflow_overflow.py) - finds the first module whose weights or activations turn into `inf` or `nan`, e.g. in fp16, and prints the values of the modules that led up to it. See [Underflow and Overflow Detection](debug/pytorch.md#underflow-and-overflow-detection).
3. [see-mem-usage.py](debug/code/see-mem-usage.py) - a small library that traces the CPU and GPU memory usage at the points you choose. See [Strategic memory allocation tracing](debug/pytorch.md#strategic-memory-allocation-tracing).
4. [collective_mismatch_analyze.py](debug/code/collective_mismatch_analyze.py) - reads the dumps of PyTorch's flight recorder and shows the collectives that hung and where in your code they were called. See [The flight recorder trace](debug/pytorch.md#the-flight-recorder-trace).
5. [printflock.py](training/tools/printflock.py) and [multi-gpu-non-interleaved-print.py](training/tools/multi-gpu-non-interleaved-print.py) - print from many processes without their lines getting interleaved. See [good old `print`](debug/pytorch.md#good-old-print).
6. [Tiny models, tokenizers and datasets](debug/tiny-scripts) - the scripts that make tiny models, tokenizers and datasets for fast debugging and testing. See [Faster Debug and Development with Tiny Models, Tokenizers and Datasets](debug/pytorch.md#faster-debug-and-development-with-tiny-models-tokenizers-and-datasets).

## Training

1. [main_process_first.py](training/tools/main_process_first.py) - runs a block of code, e.g. the preprocessing and caching of a dataset, on the main process of each node or of the whole job first, while the other processes wait, and then on the others, which find the cache ready. It works with shared and local filesystems. See [Preprocessing and caching datasets on the main process](training/datasets.md#preprocessing-and-caching-datasets-on-the-main-process).
2. [num-workers-bench.py](training/performance/benchmarks/dataloader/num-workers-bench.py) - times a `DataLoader` with `num_workers` at 0 and above. See [Asynchronous DataLoader](training/performance/README.md#asynchronous-dataloader).
3. [pin-memory-non-block-bench.py](training/performance/benchmarks/dataloader/pin-memory-non-block-bench.py) - times the transfer of batches to the GPU with and without pinned memory and non-blocking copies. See [Pinned memory and non-blocking device copy](training/performance/README.md#pinned-memory-and-non-blocking-device-copy).
4. [torch-checkpoint-convert-to-bf16](training/checkpoints/torch-checkpoint-convert-to-bf16) - converts the `.bin` files of an fp32 PyTorch checkpoint to bf16, and its safetensors files too if it has them. See [Checkpoints](training/checkpoints/README.md).
5. [torch-checkpoint-shrink.py](training/checkpoints/torch-checkpoint-shrink.py) - re-saves a checkpoint whose tensors were saved with more storage than their views use, with only the storage of the views. See [Checkpoints](training/checkpoints/README.md).

## SLURM

1. [example.slurm](orchestration/slurm/example.slurm) - a SLURM job script to start from, for a multi-node GPU job. See [Quick start](orchestration/slurm/users.md#quick-start).
2. [Launchers](orchestration/slurm/launchers) - SLURM job scripts that launch a single- or multi-node job with `torchrun`, `accelerate`, Lightning or `srun`. See [Single and Multi-Node Launchers with SLURM](orchestration/slurm/launchers/README.md).
3. [cron-hourly.slurm](orchestration/slurm/cron-hourly.slurm) and [cron-daily.slurm](orchestration/slurm/cron-daily.slurm) - jobs that reschedule themselves, to run tasks hourly or daily on a SLURM cluster. See [A self-perpetuating scheduler job](orchestration/slurm/users.md#1-a-self-perpetuating-scheduler-job).
4. [slurm-status.py](training/fault-tolerance/slurm-status.py) - checks whether a training job is running or scheduled, and emails an alert when it's neither, and [slurm-status.slurm](training/fault-tolerance/slurm-status.slurm) runs it on a schedule. See [Is-job-running watchdog](training/fault-tolerance/README.md#is-job-running-watchdog).
5. [undrain-good-nodes.sh](orchestration/slurm/undrain-good-nodes.sh) - returns to service the nodes that SLURM drained only because a job's processes were slow to exit, once no process holds their GPUs. It kills the processes still holding them first. See [Undrain nodes killed due to slow process exit](orchestration/slurm/admin.md#undrain-nodes-killed-due-to-slow-process-exit).

## Testing

1. [testing_utils.py](testing/testing_utils.py) - helpers for writing tests, e.g. decorators that skip a test when it needs more GPUs than the machine has. See [Writing and Running Tests](testing/README.md).
