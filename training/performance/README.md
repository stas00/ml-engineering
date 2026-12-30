# Software Tune Up For The Best Performance

The faster you can make your model to train the sooner the model will finish training, which is important not only to being first to publish something, but also potentially saving a lot of money.

In general maximizing throughput is all about running many experiments and measuring the outcome and choosing the one that is superior.

In certain situations your modeling team may ask you to choose some hyper parameters that will be detrimental to throughput but overall beneficial for the overall model's success.


## Glossary and concepts

- HFU: Hardware FLOPS Utilization
- MFU: Model FLOPS Utilization
- TFU: Tensor Flop Utilization

### MACs vs FLOP vs FLOPS vs FLOP/s

This section is here to try to disambiguate the common performance metric definitions and their relationship to each other.

**MAC vs FLOP**:

- 1 FLOP (FLoating point OPeration) can be one of addition, subtraction, multiplication, or division operation.

- 1 MAC (Multiply-ACCumulate) operation is a multiplication followed by an addition, that is: `a * b + c`

Thus 1 MAC = 2 FLOPs. It's also quite common for modern hardware to perform 1 MAC in a single clock cycle.

Please note that to calculate the number of MACs in relationship to FLOPs the reverse logic applies, that is MACs = 0.5 FLOPs - it's somewhat confusing since we have just said that 1 MAC = 2 FLOPs, but it checks out - observe: 100 FLOPs = 50 MACs - because there are 2 FLOPs in each MAC.

Moreover, while 1 MAC = 2 FLOPs, the reverse isn't necessarily true. That is 2 FLOPs isn't necessarily equal to 1 MAC. For example, if you did `.5*.6` 100 times it'd be 100 FLOPs, which here would equal to 100 MACs, because here only the multiply part of the MAC is executed.

**FLOP vs FLOPS vs FLOP/s**

- 1 FLOP (FLoating point OPeration) is any floating point addition, subtraction, multiplication, or division operation.

- 1 FLOPS (FLoating point OPeration per Second) is how many floating point operations were performed in 1 second - see [FLOPS](https://en.wikipedia.org/wiki/FLOPS)

Further you will find the following abbreviations: GFLOPS = Giga FLOPS, TFLOPS = Tera FLOPS, etc., since it's much easier to quickly grasp 150TFLOPS rather than 150000000000000FLOPS.

There is an ambiguity when FLOPS is used in writing - sometimes people use it to indicate the total quantity of operations, at other times it refers to operations per second. The latter is the most common usage and that is the definition used in this book.

In scientific writing FLOP/s is often used to clearly tell the reader that it's operations per second. Though this particular approach is hard to convert to a variable name since it still becomes `flops` when illegal characters are removed.

In some places you might also see FLOPs, which again could mean either, since it's too easy to flip lower and upper case `s`.

If the definition is ambiguous try to search for context which should help to derive what is meant:

- If it's a math equation and there is a division by time you know it's operations per second.
- If speed or performance is being discussed it usually refers to operations per second.
- If it talks about the amount of compute required to do something it refers to the total amount of operations.


### TFLOPS as a performance metric

Before you start optimizing the performance of your training setup you need a metric that you can use to see whether the throughput is improving or not. You can measure seconds per iteration, or iterations per second, or some other such timing, but there is a more useful metric that measures TFLOPS.

Measuring TFLOPS is superior because without it you don't know whether you are close to the best performance that can be achieved or not. This measurement gives you an indication of how far you're from the peak performance reported by the hardware manufacturer.

In this section I will use BLOOM's training for the exemplification. We used 80GB A100 NVIDIA GPUs and we trained in mixed bf16 regime. So let's look at the [A100 spec](https://www.nvidia.com/en-us/data-center/a100/) which tells us:

```
BFLOAT16 Tensor Core 	312 TFLOPS
```

Therefore we now know that if we were to only run `matmul` on huge bf16 matrices of very specific dimensions without copying to and from the device we should get around 312TFLOPS max.

Practically though, due to disk IO, communications and copying data from the GPU's memory to its computing unit overhead and because we can't do everything in bf16 and at times we have to do math in fp32 (or tf32) we can really expect much less than that. The realistic value will vary from accelerator to accelerator, but for A100 in 2022 getting above 50% (155TFLOPS) was an amazing sustainable throughput for a complex 384 GPUs training setup.

footnote: in 2023 the invention of flash attention and other techniques have pushed the bar to more than 50%.

When we first started tuning things up we were at under 100TFLOPS and a few weeks later when we launched the training we managed to get 150TFLOPS.

The important thing to notice here is that we knew that we can't push it further by much and we knew that there was no more point to try and optimize it even more.

So a general rule of thumb for when you prepare for a massive model training - ask around what's the top TFLOPS one can expect to get with a given accelerator on a multi-node setup with the specified precision - and optimize until you get close to that. Once you did stop optimizing and start training.

footnote: For 80GB A100s in 2022 that was 155, in 2023 it has been pushed to about 180TFLOPS.

footnote: When calculating TFLOPS it's important to remember that the math is different if [Gradient checkpointing](#gradient-checkpointing) is enabled, since when it's activated more compute is used and it needs to be taken into an account. Usually the cost is of an additional forward path, but recently better methods have been found that saves some of that recomputation.

For decoder transformer models the following is an estimation formula which slightly under-reports the real TFLOPS:

TFLOPS: `model_size_in_B * 4 * 2 * seqlen * global_batch_size / (time_in_sec_per_iteration * total_gpus * 1e3)`

The factor of 4 is used with activation/gradient checkpointing, otherwise it will be 3. For 100B+ models, activation checkpointing will almost always be on.

So the `3*2` is often called "model FLOPs" and `4*2` - "hardware FLOPs", correlating to MFU and HFU (model and hardware FLOPS per second divided by the accelerator's theoretical peak FLOPS)

```bash
perl -le '$ng=64; $ms=52; $gbs=1024; $sp=127; $seqlen=2048; print $ms*4*2*$seqlen*$gbs / ( $sp * $ng * 1e3)'
```
(ng = total GPUs, ms = model size in B, gbs = global batch size, sp = seconds per iteration)

Here is the same formula using `bash` env vars and which breaks down GBS into `MBS*DP*GAS` (GAS in this case corresponded to `pp_chunks` which was the number of chunks in the pipeline, but normally GAS just stands for Gradient Accumulation Steps):
```bash
echo "($MSIZE*4*2*SEQLEN*$MICRO_BATCH_SIZE*$DP_SIZE*$GAS)/($THROUGHPUT*$NNODES*$GPUS_PER_NODE*1000)" | bc -l
```
(`$GPUS_PER_NODE` = accelerators per node, so `$NNODES*$GPUS_PER_NODE` is total GPUs - the same role as `$ng` in the Perl one-liner above)

The exact formula is in Equation 3 of Section 5.1 of the [Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM](https://arxiv.org/abs/2104.04473) paper. You can see the code [here](https://github.com/bigscience-workshop/Megatron-DeepSpeed/pull/251).

footnote: For Inference only it'd be: `24Bsh^2 + 4Bs^2h` floating point operations per layer.


#### Automating FLOP calculation

Manual FLOP calculation, as explained in the previous section, is difficult to get right - many of those formulas have mistakes in them, and many models behave differently depending on various configuration settings. So it can be tricky to get the FLOP count correctly (and across many different model architectures). The PyTorch team developed an automatic way of measuring FLOPs.

```python
from torch.utils.flop_counter import FlopCounterMode

flop_counter = FlopCounterMode(mods=model, display=False, depth=None)
with flop_counter:
    model(**input).sum().backward()
total_flops =  flop_counter.get_total_flops()
```
Voila, you have the FLOPs counted for you! In theory, at least. In practice `FlopCounterMode` has proved to have multiple problems impacting performance and memory usage that as of 2026-08 it can't be relied on to replace the manual calculation - so expect to still need the formulas from the previous section, and to treat the counter as a cross-check rather than as the answer.

In my code I run it only on a 2nd iteration (as the first iteration is likely to have some additional compute that is run once). You don't need to repeat it again, you can just cache its value (well, unless you have a situation where iterations aren't the same for some reason).

So all that remains is measuring the time it took each specific iteration to run and dividing FLOPs by time in seconds and `1e12` to get the performance TFLOPS.

```
tflops = total_flops / time / 1e12
```

This will give you a slightly different value on each iteration.


### MFU vs HFU

Model FLOPS Utilization (MFU) and Hardware FLOPS Utilization (HFU) estimate how well the hardware is being utilized during `forward` and `backward` passes of the model (including any syncing networking overhead and possibly DataLoader IO).

```
MFU = Estimated_Achieved_FLOPS / Theoretical_FLOPS
HFU = Actual_Achieved_FLOPS / Theoretical_FLOPS
```

HFU measures the actual FLOPS. For example, the technique of [Gradient checkpointing/Activation Recomputation](#gradient-checkpointing) repeats all or some parts of the `forward` pass a second time, so factually more FLOS (FLoating point OperationS) are used. Whereas MFU ignores implementation details and accounts only for the theoretical needs of the computation and is thus less accurate.

[Reducing Activation Recomputation in Large Transformer Models](https://arxiv.org/abs/2205.05198) is a good paper to read about these concepts.

`Theoretical_FLOPS` is what you see on the official accelerator specs. You can find the table of these values for high end accelerators [here](../../compute/accelerator/README.md#tflops-comparison-table). So let's use H100 as an example. Its BF16 theoretical TFLOPS is 989TFLOPS.

Now, say, you measured your actual training loop's performance and it was 400TFLOPS as actual achieved FLOPS. Then your HFU is:
```
HFU = 400/989 = 40%
```

If your training recomputed nothing, your HFU and MFU would be the same. If it recomputed anything, e.g. `forward` with activation recomputation, MFU will be lower than HFU, because MFU counts only the theoretical `forward`/`backward` FLOPs while HFU also counts the extra recomputation FLOPs.

For example [Megatron-LM](https://github.com/NVIDIA/Megatron-LM) published the following stats for A100-80GB:

| Model Size | Model FLOPs Utilization | Hardware FLOPs Utilization |
| :--------: | :---------------------: | :------------------------: |
| 22B        | 41.5%                   | 43.7%                      |
| 175B       | 51.4%                   | 52.8%                      |
| 530B       | 56.0%                   | 57.0%                      |
| 1T         | 56.3%                   | 57.0%                      |

As you can see, since Megatron-LM was using activation recomputation for these trainings, MFU < HFU.

More recent H100+A100 MFU/HFU numbers have been published [here](https://github.com/mosaicml/llm-foundry/tree/main/scripts/train/benchmarking#mfu-and-hfu).

Now, whenever you see MFU or HFU numbers published you have to be careful comparing those numbers to any other similar numbers, until you know that the same way was used to calculate FLOPS. Since `HFU=Actual_Achieved_FLOPS/Theoretical_FLOPS` and `Theoretical_FLOPS` are fixed, the only variable here is the `Actual_Achieved_FLOPS` and since most of the time an estimated value is calculated based on parameter shapes, there are many versions of calculations out there, some of which are slightly imprecise whereas others are very imprecise. Compilers may also impact the effective FLOPs, by optimizing some operations away. Moreover you don't know how iteration time was measured.

To recall `TFLOPS = FLOS / iteration_duration`. So, in order to do a fair comparison the 2 main questions to ask are:
1. Was the total used floating point operations calculated in the same way?
2. Was the time component calculated back-to-back of each iteration, including the `DataLoader` and logging, vs only `fwd`+`bwd` parts.

If either one or both of these mismatch then you can't make a fair comparison.

Unfortunately, most of the time papers and blog posts just report the MFU number w/o a link to how it was calculated.

But, do not fear, if you have trouble comparing your results with competing results, remember the measurement artifacts described above. These artifacts do not improve the bottom-line throughput, thus, as long as you consistently use whatever way you choose to calculate TFLOPS, you will immediately see when your application's performance has improved or degraded, as relative numbers are most important for you.

#### MFU is a very rough approximation

Most of the training/finetuning regimes use a mixed precision, yet when MFU/HFU are calculated the fastest format's compute is used. For example, for a BF16-mixed precision training some parts of the compute are done in BF16, yet others in FP32! but we measure the FLOPS as if everything was done in BF16, which, of course, leads to a very imprecise measurement. Ideally, each segment of the compute will be measured separately to account to when which format was used. The reason it sort of works is because the smaller format compute usually dominates those mixed precision training regimes.

Moreover, depending on the cluster setup - in particular storage IO and network IO are heavily involved, the same software may deliver different MFUs, because not all clusters are created equal. Therefore it's OK to compare your particular setup's MFU before and after the optimization, but it's very difficult to compare your setup's MFU to another team's cluster's MFU.

### TFU

Tensor Flop Utilization (TFU) estimates the share of the peak Tensor Core throughput that a workload achieves. Tensor Cores are the units that run the matrix multiplications, which make up nearly all the FLOPs of training a transformer. TFU counts every matrix multiplication the Tensor Cores run, the recomputed ones included, so it measures HFU, not MFU, but it is read from the GPU's own counters instead of being computed from an estimated FLOP formula and measured time. [Instant GPU Efficiency Visibility at Fleet Scale](https://arxiv.org/abs/2605.20799) defines TFU, under the name Overall FLOP Utilization (OFU), and measures its accuracy, and NVIDIA's post [Measure GPU Compute Efficiency at Scale with NVIDIA Tensor Flop Utilization](https://developer.nvidia.com/blog/measure-gpu-compute-efficiency-at-scale-with-nvidia-tensor-flop-utilization/) shows how to collect it. TFU combines two counters:

1. Tensor Core activity: the fraction of cycles the Tensor Cores are busy.
2. The SM clock: the clock of the streaming multiprocessors (SMs), the GPU's compute units, which drops below its maximum when the GPU hits its power or thermal limit.

```
TFU = Tensor_Core_activity * min(SM_clock / Reference_clock, 1)
```

The reference clock is the clock at which the published peak TFLOPS is reached. On H100 SXM the Tensor Cores boost to at most 1830MHz in BF16, FP16, FP8 and TF32, according to Table 3 of NVIDIA's [H100 white paper](https://resources.nvidia.com/en-us-hopper-architecture/nvidia-h100-tensor-c), and at that clock their 132 SMs reach the published dense BF16 peak of 989 TFLOPS. H200 SXM has the same SMs and peak, so the same 1830MHz applies. For all other work the SM boosts to 1980MHz, so the SM clock can read above the reference clock, and the `min` keeps such a reading from counting as more than the peak. For other GPUs, use the Tensor Core Clock column of the [clock table](../../compute/accelerator/README.md#clock-speed). The clock ratio turns busy cycles into a share of the peak: Tensor Cores that are busy every cycle at 1500MHz on an H100 run 1500 of the 1830 cycles a microsecond that the peak assumes, so they deliver `1500 / 1830 = 0.82` of its peak, 811 of its 989 TFLOPS. A job's TFU is the average over all its GPUs and over the run time.

**TFU vs HFU - Pros and Cons**

TFU has three pros against HFU computation:

1. It needs no FLOP count. HFU divides a hand-derived FLOP count by the step time, and such counts are often wrong.
2. It is correct whatever the mix of precisions. When a job mixes precisions, dividing its FLOP rate by the peak of a single precision distorts HFU, as it does MFU, as explained in [MFU is a very rough approximation](#mfu-is-a-very-rough-approximation). FP8, FP16, BF16 and TF32 all run on the same Tensor Cores at the same Tensor Core clock, so TFU needs no per-precision peak.
3. It catches errors in HFU's FLOP count. With a correct count that includes every recomputation, HFU and TFU agree within a point or two, as in the training runs below, so a larger gap means an error in one of them. The paper found errors in a training framework's count with TFU: its MFU was above TFU, which can't happen, since MFU can't exceed HFU.

TFU has three cons against HFU computation:

1. It needs the Tensor Core clock as its reference clock, which no API reports and NVIDIA publishes for only some GPUs. The maximum SM clock that the NVIDIA Management Library (NVML) reports is 6-9% higher on H100, H200, B200 and B300, and 3% on GB200 and GB300, so a TFU computed with it reads nearly that much low, as the NVIDIA post's does on B200, GB200 and GB300, for which NVIDIA publishes no Tensor Core clock. A framework that keeps a table of peak TFLOPS for MFU can derive the Tensor Core clock from the peak, the SM count and the FLOPs per clock per SM, as in [How to calculate theoretical TFLOPS](../../compute/accelerator/README.md#how-to-calculate-theoretical-tflops).
2. It gives a FLOP rate only when the job runs a single precision, by multiplying TFU by that precision's dense peak: on an H100 a TFU of 0.5 is 495 TFLOPS in BF16 and 990 in FP8. When a job mixes precisions, the FLOP rate needs the share of Tensor Core time spent in each, while HFU's comes straight from its FLOP count and the step time.
3. It is harder to collect. The only thing MFU and HFU measure is the step time, which the training loop measures itself and which is already in step across the ranks. TFU's counters come from outside the training loop: from a separate program such as NVIDIA's Data Center GPU Manager (DCGM) or `nvidia-smi`, or from a thread that samples them, and the framework then has to get those readings, line them up with its steps and combine them across the ranks.

#### Measuring TFU

This section measures TFU on NVIDIA GPUs with NVIDIA's tools. [TFU on other vendors' GPUs](#tfu-on-other-vendors-gpus), at its end, suggests how to do the same on other GPUs.

To measure TFU on a node ideally use Nsight Systems, as shown below; DCGM and `nvidia-smi` are fine for watching a cluster, but on a GPU at its power limit the TFU computed from their readings comes out too high, for the reasons below.

First, here are the 2 ways to gather the Tensor core activity and SM clock counters for monitoring:

1. DCGM collects both counters, and its `dcgmi` tool reports them:

   ```bash
   dcgmi dmon -e 1004,100 -d 1000
   ```

   `-e` picks the fields to report: 1004 is the Tensor Core activity as a fraction, and 100 is the SM clock in MHz. `-d` is how often `dcgmi` samples them, in milliseconds, here once a second.

2. Alternatively, `nvidia-smi` reports them on Hopper and newer GPUs, reading the Tensor Core activity from their GPU Performance Monitoring (GPM) counters:

   ```bash
   nvidia-smi dmon -s c --gpm-metrics 5 -d 1
   ```

   `-s c` reports the clocks, of which `pclk` is the SM clock in MHz. `--gpm-metrics 5` reports GPM's Tensor Activity as `mmaact`, in whole percent. `-d` is how often `nvidia-smi` samples them, in seconds, here once a second.

On an H200 running a matrix multiplication the two tools read nearly the same activity, 0.937 from `dcgmi` and 93% from `nvidia-smi`, but during training `nvidia-smi` read up to 3 points lower, so compare runs measured with the same tool.

The two counters are measured differently. The Tensor Core activity is a hardware average over the time since the previous sample. The SM clock that DCGM and `nvidia-smi` report is the clock's value at the moment of the read, not a count of the cycles that went by. TFU needs the number of cycles that went by in the same time as the activity, and this causes two problems:

1. **A sparse sample multiplies a long average by a momentary clock.** In a training step an H200's clock swings between 1200-1500MHz during Tensor Core work, held down by the power limit, and 1980MHz during the rest of the step, which is about a quarter of it in the 32Ki training run in [TFU vs HFU in training](#tfu-vs-hfu-in-training), so one clock read describes only one of the two. Sampling that 5-minute run every 30 seconds gave a TFU of 52.3% to 55.5%, depending on where the windows started, against 53.2% from one-second samples. In [the paper](https://arxiv.org/abs/2605.20799)'s 50-minute matrix multiplication runs on GB200, whose clock is steady, the 95% confidence interval of 30-second samples stayed within ±0.22 points. In training they also read high: averaged over every starting point, 0.8 points above one-second samples at 32Ki and 0.7 at 64Ki, an offset that a longer run doesn't average away. So a cluster monitor can sample every 30 seconds if it accepts that offset, while a run of a few minutes needs one-second samples.

2. **When the GPU sets its own clock at the power limit, the reported clock can be higher than the clock it actually runs at.** Sampling more often doesn't fix this one. NVIDIA Nsight Systems instead counts the cycles that elapse in each sample and divides them by the sample's duration, which this section calls the *counted clock*: its GPC Clock Frequency metric is `gpc__cycles_elapsed.avg.per_second`, the cycles of each Graphics Processing Cluster (GPC) counted over the sample, averaged over the clusters and divided by the sample's duration. In the table, "timed" is the FLOPs of the work divided by its run time, as a share of the 989 TFLOPS peak:

| Workload                                    | Timed | Activity |     Clock | TFU   |
| :------------------------------------------ | ----: | -------: | --------: | ----: |
| bf16 matmul 8192x8192, run 1, Nsight        | 65.7% |    0.939 |   1303MHz | 66.9% |
| bf16 matmul 8192x8192, run 2, DCGM          | 66.5% |    0.938 |   1454MHz | 74.5% |
| FlashAttention-3 32Ki fwd and bwd, Nsight   | 62.5% |    0.773 |   1490MHz | 62.8% |
| FlashAttention-3 32Ki fwd and bwd, DCGM     | 62.5% |    0.771 |   1658MHz | 69.8% |

What the runs in the table show:

- **The clock DCGM reports is wrong:** the two matrix multiplication runs did the same work at the same activity. At 1454MHz against 1303MHz the second would have been 12% faster, but it was 1.2% faster. Nsight Systems counted about 10% fewer cycles than DCGM's clock implied. I don't know why the reported clock reads high, but the counted clock is the one that agrees with the work done. How high it reads differs between GPUs: here an H200's read about 12% high (1454 against 1303MHz), and in a sustained matmul one B200's read about 11% high and one B300's within 2% (see *Why MSMF is well below Theory* under the [MAMF table](../../compute/accelerator/README.md#maximum-achievable-and-sustainable-matmul-flops-comparison-table)).
- **Same run, two tools:** the FlashAttention-3 run was read by both tools at once, so the activity is nearly the same (0.773 against 0.771) and the TFU gap comes from the clock.
- **Counted against reported clock:** with the counted clock TFU is 0.3-1.2 points above the timed share, below the paper's 1.9-point mean absolute error for H100 fp16 matrix multiplications, which falls to 0.06 points once the work of padding the matrices to whole tiles is counted. With the reported clock it is 7-8 points high.
- **Locked clock:** with the clock locked by `nvidia-smi -lgc`, TFU from DCGM came 1.1-1.3 points above the timed share, both at 1200MHz, below the power limit, and with 1830MHz requested, where the power limit held DCGM's clock reading to about 1340MHz.
- **Easy to miss:** DCGM's 74.5% looks plausible next to the 76.3% of peak that the H200 sustains in its [best matrix multiplication](../../compute/accelerator/README.md#maximum-achievable-and-sustainable-matmul-flops-comparison-table), while the run achieved 66.5%.

DCGM and `nvidia-smi` report only the clock at the moment of each read, which reads high when the GPU sets its own clock at the power limit, while Nsight Systems reports the counted clock that TFU needs. So to measure TFU on a node, run Nsight Systems on it while the training runs. The command below samples every GPU of the node, 10,000 times a second by default, for as long as `sleep 300` runs, so the training program isn't started under `nsys` or changed:

```bash
nsys profile -t none --gpu-metrics-devices=all -o tfu-$(hostname) sleep 300
nsys export --type sqlite -o tfu-$(hostname).sqlite tfu-$(hostname).nsys-rep
```

Sampling GPU metrics needs admin rights, or a driver loaded with `NVreg_RestrictProfilingToAdminUsers=0`. NVIDIA's [Nsight Systems User Guide](https://docs.nvidia.com/nsight-systems/UserGuide/index.html) says it can't share the counters with DCGM. On the H200 used here `dcgmi dmon` and the capture did run together, but if either fails to start, run `dcgmi profile --pause` before the capture and `dcgmi profile --resume` after it; meanwhile DCGM's profiling fields read blank on the whole node.

Start the capture after the training's warmup steps and make sure the training is still running when the capture ends, so that the samples cover only training steps. For a multi-node job, run it on every node at once, e.g. with `pdsh`, and copy the `.sqlite` files to one place. Every GPU has to be in the average, because the ranks don't all do the same work: with expert parallelism the GPUs hosting busier experts do more matrix multiplications. Then run the script below on the files, e.g. `python tfu.py tfu-*.sqlite`. It pairs each sample's activity with its clock by timestamp and GPU (`typeId`), and averages their product over every sample of every GPU. The export stores the clock in Hz despite the MHz in its name, and 1830 is the H100 SXM and H200 SXM reference clock:

```python
import sqlite3, sys

total = count = 0
for path in sys.argv[1:]:
    db = sqlite3.connect(path)
    ids = dict(db.execute(
        "select metricName, metricId from TARGET_INFO_GPU_METRICS"))
    clk = ids["GPC Clock Frequency [MHz]"]
    act = ids["Tensor Active [Throughput %]"]
    s, n = db.execute(f"""
        select sum(a / 100.0 * min(c / 1e6 / 1830, 1)),
               count(*) from (
          select max(case when metricId = {act} then value end) as a,
                 max(case when metricId = {clk} then value end) as c
          from GPU_METRICS where metricId in ({act}, {clk})
          group by timestamp, typeId)
        where a is not null and c is not null""").fetchone()
    total += s or 0
    count += n
print(f"TFU {total / count:.1%}")
```

Nsight Systems can't watch a cluster, though: each run is a profiling session of fixed length whose report has to be exported and processed. Continuous monitoring gets its counters from DCGM, despite the clock error above. NVIDIA's DCGM Exporter, which on Kubernetes comes with the GPU Operator, publishes both counters to Prometheus, and DCGM's [workload labels](https://docs.nvidia.com/datacenter/dcgm/latest/installation/install-dcgm-exporter.html#add-workload-labels) tag each GPU's metrics with the pod or Slurm job using it, the Slurm job in the `hpc_job` label. A job's TFU is then a Prometheus query that averages over all its GPUs, on every node, and over its run time. This query, adapted from [NVIDIA's post](https://developer.nvidia.com/blog/measure-gpu-compute-efficiency-at-scale-with-nvidia-tensor-flop-utilization/), gives the TFU of Slurm job 123456, which ran for 24 hours on H100s, when run as the job ends, since `[24h:30s]` covers the 24 hours before the query runs:

```promql
avg_over_time(
  avg(
    DCGM_FI_PROF_TENSOR_UTIL_RATIO{hpc_job="123456"}
    * on (UUID)
    clamp_max(DCGM_FI_DEV_SM_CLOCK_HERTZ{hpc_job="123456"} / 1.83e9, 1)
  )[24h:30s]
)
```

The query needs DCGM Exporter 4.9.0 or later, which publishes field 1004 as `DCGM_FI_PROF_TENSOR_UTIL_RATIO` and the SM clock in Hz as `DCGM_FI_DEV_SM_CLOCK_HERTZ`, hence the reference clock of `1.83e9` Hz. Set the exporter's collection interval and Prometheus' scrape interval to 30 seconds or less, as the post advises. On GPUs that reach their power limit with the default clock settings this TFU reads high, for the second reason above: 7 to 8 points for the matrix multiplication and FlashAttention-3 in the table, and 5.0 and 5.5 points on GPU 0 of the training runs below. Since the error varies with the workload, a difference of a few points between two jobs is within it, so when the absolute value matters, measure a node with Nsight Systems.

##### TFU on other vendors' GPUs

AMD Instinct GPUs have both counters, but I haven't measured TFU on them. AMD's [Device Metrics Exporter](https://instinct.docs.amd.com/projects/device-metrics-exporter/en/latest/configuration/metricslist.html), the counterpart of DCGM Exporter, publishes the activity of the matrix cores, AMD's MFMA units, to Prometheus as `GPU_PROF_TENSOR_ACTIVE_PERCENT` on MI200 and MI300 GPUs, once its profiler metrics are turned on, which they aren't by default. It also publishes `GPU_PROF_GRBM_COUNT`, the number of free-running GPU cycles, which might serve as a counted clock. The reference clock is the clock at which AMD publishes the peak, the same in both clock columns of the [clock table](../../compute/accelerator/README.md#clock-speed), e.g. 2100MHz on MI300X. Before trusting the result, check it against a timed matrix multiplication as in the table above, for three reasons:

- **Busy time, not elapsed time:** the activity is a share of the GPU's active cycles, `GRBM_GUI_ACTIVE`, so a job that leaves the GPU idle reads high unless the activity is multiplied by the share of time the GPU was busy.
- **A recent fix:** an 8192x8192 FP16 matrix multiplication on an MI300X read 11% activity against 46% of peak from its timing, and AMD changed the formula after that report ([ROCm/rocprofiler#147](https://github.com/ROCm/rocprofiler/issues/147)).
- **One profiler at a time:** like DCGM's, these metrics can't be collected while another profiler uses the counters.

#### TFU vs HFU in training

TFU counts every cycle the Tensor Cores are busy, recomputation included, so it should match an HFU whose FLOP count includes every recomputation. To check how closely, I trained Llama-3.1-8B with [benchmark.py](../../insights/when-to-upgrade-gpus/benchmark.py), changed only to log each step's start and end time and FLOP counts and to start the Nsight Systems capture after warmup:

- **Hardware and software:** one 8x H200 node, PyTorch 2.14.0.
- **Parallelism:** DeepSpeed ZeRO-3, with the optimizer offloaded to CPU memory.
- **Memory and speed:** full activation checkpointing, bf16 mixed precision, FlashAttention-3 and the [Liger](https://github.com/linkedin/Liger-Kernel) kernels.
- **Batch:** one sequence per GPU per step, so the tokens per GPU are its sequence length.
- **Timing:** after two warmup steps, the 32Ki run timed 50 steps over 337 seconds and the 64Ki run 21 steps over 344 seconds. The step times include the optimizer step on the CPU.

MFU uses the benchmark's FLOP estimate. HFU adds every recomputation: the decoder layers' forward, which activation checkpointing runs a second time, and the attention scores, which FlashAttention's backward recomputes once more. MFU and HFU are each a share of the 989 TFLOPS peak. TFU is averaged over the samples taken during the timed steps, from Nsight Systems on GPU 0, and from DCGM on GPU 0 and on all 8 GPUs:

| Tokens per GPU | MFU   | HFU   | TFU Nsight, GPU 0 | TFU DCGM, GPU 0 | TFU DCGM, 8 GPUs |
| :------------- | ----: | ----: | ----------------: | --------------: | ---------------: |
| 32Ki           | 34.7% | 47.9% |             48.4% |           53.4% |            53.2% |
| 64Ki           | 39.0% | 55.0% |             55.4% |           60.9% |            60.9% |

From the table, and from a trace of the 32Ki run:

- **TFU against HFU:** TFU from Nsight Systems is 0.5 points above HFU at 32Ki and 0.4 at 64Ki tokens per GPU, within the 0.3-1.2 point excess of the runs in the earlier table.
- **MFU against TFU:** MFU, which counts no recomputation, is 13.7 and 16.4 points below TFU, since TFU counts the recomputed work too.
- **The recomputation grows with the sequence length:** attention, whose cost grows with the square of the sequence length, is 36% of the benchmark's FLOP estimate at 32Ki and 53% at 64Ki, so there is more to recompute.
- **Split by kernel:** a separate capture of three steps at 32Ki, with kernel tracing on (`-t cuda`), splits the same counters by the kernel running at each sample. The samples during the GEMM kernels, the matrix multiplications of the linear layers, account for 284 TFLOPS of the trace's average rate, against 283 from HFU's FLOP count. The samples during the other kernels, mostly FlashAttention's, account for 188, against 186.
- **DCGM:** in training DCGM read slightly less activity than Nsight Systems, 0.645 against 0.663 at 32Ki, but its clock read 7% high, 1565MHz against 1459MHz, so its TFU still came out 5 points high. Neither TFU is the activity times the average clock: TFU is averaged sample by sample, and the clock is lowest when the Tensor Cores are busiest, so Nsight's 0.663 and 1459MHz give 48.4%, not the 52.9% of their product.
- **One GPU for the node:** DCGM's TFU on GPU 0 and on all 8 GPUs differs by at most 0.2 points, as every rank of this dense model does the same work, so Nsight Systems on GPU 0 stands for the node.

These results cover only the timed steps of two benchmark runs. The [NVIDIA post](https://developer.nvidia.com/blog/measure-gpu-compute-efficiency-at-scale-with-nvidia-tensor-flop-utilization/) estimates 17.2% TFU for LLM training across a fleet, over a much broader mix of jobs, so it isn't a baseline for a single tuned run.

So TFU measured with a counted clock is an HFU that needs no manual FLOP count:

- **Use TFU to triage:** compare similar jobs and flag the ones with low Tensor Core utilization, without knowing what model they run, then profile those to find out why.
- **Report MFU:** keep MFU for the number you report, since it doesn't credit recomputation.
- **HFU above TFU:** check the FLOP formula and the peak it divides by first, then whether TFU's reference clock is NVML's maximum SM clock, which makes TFU read 3-9% low. [The paper](https://arxiv.org/abs/2605.20799) traced two such cases to errors in a training framework's FLOP formula, one of which reported an MFU of 24.5% against a TFU of 15.6%, which can't be right, since MFU can't exceed HFU and HFU should match TFU.
- **HFU well below TFU:** check whether its FLOP count misses any recomputation, and whether the TFU came from DCGM, whose clock reads high on GPUs at their power limit.


## How To Improve Speed and Save Memory

The more GPU memory you have for your batch size (BS) the more efficient the GPUs will be at performing compute, and the faster you will complete your task since you will be able to go through data faster.

Of course, this section is crucial for when you get GPU OOM with even BS=1 and you don't want to rent/buy more hardware.


Here is an overview of what features can help to either improve speed or save memory

| Method                   | Speed  | Memory |
| :----------------------  | :----  | :----- |
| Gradient accumulation    | Yes    | Yes    |
| Gradient checkpointing   | No*    | Yes    |
| Mixed precision training | Yes    | No     |
| Batch size               | Yes    | Yes    |
| Optimizer choice         | Yes    | Yes    |
| DataLoader               | Yes    | No     |
| DeepSpeed ZeRO           | No     | Yes    |
| Flash Attention          | Yes    | Yes    |

\* Gradient checkpointing slows things down for the given batch size, but since it frees up a lot of memory, enabling a much larger BS, it actually improves the overall speed.


### Anatomy of Model's Operations

Transformers architecture includes 3 main groups of operations grouped below by compute-intensity.

1. **Tensor Contractions**

    Linear layers and components of Multi-Head Attention all do batched **matrix-matrix multiplications**. These operations are the most compute-intensive part of training a transformer.

2. **Statistical Normalizations**

    Softmax and layer normalization are less compute-intensive than tensor contractions, and involve one or more **reduction operations**, the result of which is then applied via a map.

3. **Element-wise Operators**

    These are the remaining operators: **biases, dropout, activations, and residual connections**. These are the least compute-intensive operations.

This knowledge can be helpful to know when analyzing performance bottlenecks.

This summary is derived from [Data Movement Is All You Need: A Case Study on Optimizing Transformers 2020](https://arxiv.org/abs/2007.00072)


### Anatomy of Model's Memory Usage

We've seen that training the model uses much more memory than just putting the model on the GPU. This is because there are many components during training that use GPU memory. The components on GPU memory are the following:

1. model weights
2. optimizer states
3. gradients
4. forward activations saved for gradient computation
5. temporary buffers
6. functionality-specific memory

A typical model trained in mixed precision with AdamW requires 18 bytes per model parameter plus activation memory and temp memory.

Let's look at the details.

**Model Weights:**

- 4 bytes * number of parameters for fp32 training
- 6 bytes * number of parameters for mixed precision training (maintains a model in fp32 and one in fp16/bf16 in memory)

**Optimizer States:**

- 8 bytes * number of parameters for normal AdamW (maintains 2 states)
- 4 bytes * number of parameters for AdamW running at bf16. See [this work](https://github.com/huggingface/transformers/pull/21312) that uses `AnyPrecisionAdamW`.
- 4 bytes * number of parameters for optimizers like SGD with momentum (maintains only 1 state) or LION, or Adafactor (and others) (Adafactor uses some additional memory beside 4 bytes)
- 2 bytes * number of parameters for 8-bit AdamW optimizers like [bitsandbytes](https://github.com/bitsandbytes-foundation/bitsandbytes)

**Gradients**

- 4 bytes * number of parameters for either fp32 precision and in some frameworks with mixed half-precision training.
- 2 bytes * number of parameters for non-mixed half-precision and in some frameworks with mixed half-precision training.

**Forward Activations**

- size depends on many factors, the key ones being sequence length, hidden size and batch size.

There are the input and output that are being passed and returned by the forward and the backward functions and the forward activations saved for gradient computation.

Here is a rough breakdown of activation memory per GPU:

1. Activation working memory: `dtype_size * num_of_hidden_states_copies * bs * seqlen * hidden_size`
2. Activation checkpoints memory: `dtype_size * num_layers * bs * seqlen * hidden_size`
3. Logits working memory: `fp32_size * bs * seqlen * vocab_size`

In all the following calculations:
- `dtype_size`: size of the one element of `dtype` being used, e.g. `1` byte for fp8, `2` for bf16, `4` for fp32, etc. - see [Tensor precision / Data types](../dtype.md) for the full set
- `fp32_size`: `4` bytes
- `bs`: batch size
- `hidden_size`: hidden size of the model
- `seqlen`: the sequence length
- `num_layers`: the number of layers the model has
- `vocab_size`: vocabulary size

And `dtype_size * bs * seqlen * hidden_size` is the size of the `hidden_states` tensor, because that's its shape `[bs, seqlen, hidden_size]` multiplied by the size in bytes of a single element.

In the following explanation let's use the Llama-3 architecture and its [8B configuration](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct/blob/main/config.json):
```
hidden_size=4096
num_layers=32
vocab_size=128256
```

and let's use
```
dtype=bf16 (2 bytes)
bs=1
seqlen=32768
```

We can immediately calculate the size of `hidden_states` tensor in bf16 to be: `2 * 1 * 32768 * 4096 / 2**30 = 0.25GiB`

Part 1. So first let's calculate how much working memory is needed to process a single layer forward:

`activation_memory_per_layer = num_of_hidden_states_copies * dtype_size * bs * seqlen * hidden_size`

The `num_of_hidden_states_copies` is typically between 20 and 50 and will vary between different model architectures. To get a good feeling for the variations - let's measure a handful of models using [activation-memory-per-layer.py](benchmarks/activation-memory-per-layer.py). What we get is:
```
24.0 "HuggingFaceTB/SmolLM2-360M"
28.0 "meta-llama/Llama-3.1-8B-Instruct"
28.0 "mistralai/Mistral-7B-Instruct-v0.3"
29.8 "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B"
38.0 "Qwen/Qwen3-4B"
48.0 "google/gemma-1.1-2b-it"
```

So it's easy to see that Gemma makes two times more copies of `hidden_states` than SmolLM2 to compute a single layer forward.

It'd be difficult to compare the models exactly if their `hidden_size` isn't the same, but comparing the `num_of_hidden_states_copies` co-efficient is easy.

Clearly some architectures allocate additional memory besides copies of `hidden_states` as can be seen with `deepseek-ai/DeepSeek-R1-0528-Qwen3-8B` whose co-efficient isn't an integer.

Now to our example model:

`activation_memory_per_layer = 2 * 28 * 1 * 32768 * 4096 / 2**30 = 7GiB` (`28` came from the measurements output a few paragraphs earlier for `meta-llama/Llama-3.1-8B-Instruct`).

Part 2. Now that we know the memory allocated by each layer, 2 possible things will happen next depending on whether [gradient checkpointing](#gradient-checkpointing) is enabled or not:

- If it's enabled, then we need to store `num_layers * hidden_states`.

In our example that would be: `32 * 0.25 = 8GiB` (we calculated `hidden_states = 0.25GiB` earlier).

- If it's not enabled, then activation memory will grow to `num_layers * activation_memory_per_layer`.

In our example that would be: `32 * 7 = 224GiB`

Notice 8GiB vs 224GiB - that's a huge difference - therefore, clearly everybody activates the [gradient checkpointing](#gradient-checkpointing) feature despite the cost of recalculating the forward pass a second time.

Part 3. Finally we have the loss calculation which typically requires manifesting the logits in fp32 and here the `vocab_size` dimension is typically the biggest dimension, hence: `fp32_size * bs * seqlen * vocab_size`

In our example that would be: `4 * 1 * 32768 * 128256 /  2**30 = 15.7GiB` (~16GiB)

As you can see logits will use more memory than all the checkpointing activations for this model.

Moreover, practically you typically end up with a factor of 6 instead of 4 for `dtype_size`, since usually `logits` is first created in the lower precision and then upcast to fp32 so you have 2 copies of it, thus `2+4=6`.

Part 4. Total required activation memory is the sum of memory needed to compute one layer forward + activation checkpoints + logits activation memory when using gradient checkpointing. When not using gradient checkpointing it's the sum of 2 and 3, i.e. all the forwards activations and the logits memory.

In our example:

- w/ gradient checkpointing: `7 + 8 + 16 = 31GiB`
- w/o gradient checkpointing: `224 + 16 = 240GiB`

**Temporary Memory**

Additionally there are all kinds of temporary variables which get released once the calculation is done, but in the moment these could require additional memory and could push to OOM. Therefore when coding it's crucial to think strategically about such temporary variables and sometimes to explicitly free those as soon as they are no longer needed.

**Functionality-specific memory**

Then your software could have special memory needs. For example, when generating text using beam search, the software needs to maintain multiple copies of inputs and outputs.


For **inference**, the math is very similar to training, minus optimizer states and gradients. And for model weights there is just a single multiplier of the number of parameters:

- 4 bytes in fp32
- 2 bytes in fp16/bf16
- 1 byte in fp8/int8
- 0.5 bytes in fp4/int4

See [Model Weights in the inference chapter](../../inference/README.md#model-weights) for lower-precision and quantized formats, including fp8, fp6, fp4, integer quantization, and MX formats.

Another excellent resource that takes you through the memory needs and other requirements is [Transformer Math 101](https://blog.eleuther.ai/transformer-math/).

The [EAI cookbook](https://github.com/EleutherAI/cookbook) contains a set of [calculation scripts](https://github.com/EleutherAI/cookbook/tree/main/calc) that can output the theoretical memory overhead for a given training or inference calculation run based on your configuration and setup.

There is a very handy [GPU VRAM Estimator](https://vram.asmirnov.xyz/) from Alexander Smirnov, and [the notes to how it works](https://asmirnov.xyz/vram).



### Additional GPU memory usage

In addition to the memory usage described in the previous section, there are other consumers of the GPU memory - so you never get the full memory for your model's use.

#### Preloaded CUDA kernels memory usage

When PyTorch uses CUDA for the first time, it may use up 0.5-2GiB of GPU memory, reducing the GPU's total available memory. This memory won't be accounted for by torch memory profiler.

The size of allocated memory for cuda kernels varies between different GPUs, and also it can be different between pytorch versions. Let's allocate a 4-byte tensor on cuda and check how much GPU memory is used up upfront.

With `pytorch==1.10.2`:
```bash
$ CUDA_MODULE_LOADING=EAGER python -c "import torch; x=torch.ones(1).cuda(); free, total = map(lambda x: x/2**30, torch.cuda.mem_get_info()); \
used=total-free; print(f'pt={torch.__version__}: {used=:0.2f}GiB, {free=:0.2f}GiB, {total=:0.2f}GiB')"
pt=1.10.2: used=1.78GiB, free=77.43GiB, total=79.21GiB
```

With `pytorch==1.13.1`:
```bash
$ CUDA_MODULE_LOADING=EAGER python -c "import torch; x=torch.ones(1).cuda(); free, total = map(lambda x: x/2**30, torch.cuda.mem_get_info()); \
used=total-free; print(f'pt={torch.__version__}: {used=:0.2f}GiB, {free=:0.2f}GiB, {total=:0.2f}GiB')"
pt=1.13.1: used=0.90GiB, free=78.31GiB, total=79.21GiB
```

The older pytorch "wasted" 1.78GiB of an A100 where the newer used only 0.9GiB - and 0.9GiB recovered can be the saving grace in an OOM situation.

Do not read that as a one-way trend, though. This overhead is a side effect of how a given pytorch and CUDA version happen to package and load their kernels, so it moves in both directions between releases: it nearly halved from `1.10.2` to `1.13.1`, then edged back up slightly by `2.1.1` below. The figures here are from 2022-2023 and are kept because they show how wide the swing can be - close to a gigabyte on the same GPU purely from a version change. Treat them as an illustration of the effect rather than as numbers to plan against, and run the one-liner above on your own combination of GPU, pytorch and CUDA to get the figure that actually applies to you.

`CUDA_MODULE_LOADING=EAGER` is needed in the recent pytorch version if we want to force cuda kernels pre-loading, which are otherwise lazy-loaded on demand. But do not use this setting in production since it's likely to use more memory than needed. The whole point of lazy-loading is to load only the kernels that are needed.

With `pytorch==2.1.1`:
```bash
$ CUDA_MODULE_LOADING=EAGER python -c "import torch; x=torch.ones(1).cuda(); free, total = map(lambda x: x/2**30, torch.cuda.mem_get_info()); \
used=total-free; print(f'pt={torch.__version__}: {used=:0.2f}GiB, {free=:0.2f}GiB, {total=:0.2f}GiB')"
pt=2.1.1+cu121: used=0.92GiB, free=78.23GiB, total=79.15GiB
```
As compared to the lazy mode:
```bash
$ python -c "import torch; x=torch.ones(1).cuda(); free, total = map(lambda x: x/2**30, torch.cuda.mem_get_info()); \
used=total-free; print(f'pt={torch.__version__}: {used=:0.2f}GiB, {free=:0.2f}GiB, {total=:0.2f}GiB')"
pt=2.1.1+cu121: used=0.47GiB, free=78.68GiB, total=79.15GiB
```
There is a 450MiB difference, but here we only loaded kernels to do `torch.ones` - the actual memory allocated at run time with other code using torch API will be somewhere between 0.47 and 0.92GiB.


#### `torch.distributed` memory usage

When using `torch.distributed` expect ~1-2GiB of GPU memory taken away just to initialize things - the more GPUs the higher the memory used. Different backends are likely to use a different amount of memory. And this memory won't be accounted for by torch memory profiler.

Here is [torch-dist-mem-usage.py](distributed/torch-dist-mem-usage.py) that demonstrates the actual memory usage:

```bash
$ python -u -m torch.distributed.run --nproc_per_node=2 --rdzv_endpoint localhost:6000  --rdzv_backend c10d \
torch-dist-mem-usage.py
[...]
[0] mp: before barrier
[0] mp: MA 0.00 GiB | Max_MA 0.00 GiB | CA 0.00 GiB | Max_CA 0.00 GiB | NV 0.55 GiB | CPU Virtual Memory:  used = 68.79 GiB, percent = 3.4%
[0] mp: after barrier
[0] mp: MA 0.00 GiB | Max_MA 0.00 GiB | CA 0.00 GiB | Max_CA 0.00 GiB | NV 2.00 GiB | CPU Virtual Memory:  used = 69.33 GiB, percent = 3.5%
[0] mp: after 2nd barrier
[0] mp: MA 0.00 GiB | Max_MA 0.00 GiB | CA 0.00 GiB | Max_CA 0.00 GiB | NV 2.00 GiB | CPU Virtual Memory:  used = 69.33 GiB, percent = 3.5%
[0] mp: after dist destroy
[0] mp: MA 0.00 GiB | Max_MA 0.00 GiB | CA 0.00 GiB | Max_CA 0.00 GiB | NV 1.28 GiB | CPU Virtual Memory:  used = 69.25 GiB, percent = 3.5%
[0] mp: after dist destroy
[0] mp: MA 0.00 GiB | Max_MA 0.00 GiB | CA 0.00 GiB | Max_CA 0.00 GiB | NV 1.28 GiB | CPU Virtual Memory:  used = 69.25 GiB, percent = 3.5%
```

So you can see that the [CUDA kernels](#preloaded-cuda-kernels-memory-usage) took 0.55GiB (first line `NV 0.55 GiB`), but when `dist.barrier` was run an additional 1.5GiB were consumed. If you run `init_process_group` with `device_id` arg then the additional memory allocation will move to that call instead and less will be used by `dist.barrier`.

#### Choosing between `nccl`, `nccl2` and `nccl-lazy`

Starting from PyTorch 2.14, PyTorch's distributed package includes a second implementation over the same NCCL library. Despite its name, `nccl2` is not NCCL version 2 and does not replace NCCL's collective algorithms. What it changes is how PyTorch creates, splits, waits for and aborts the communicators those collectives run on. In PyTorch 2.14, `init_process_group("nccl")` still selects the established `ProcessGroupNCCL`; select the new implementation explicitly with `backend="nccl2"`, or set `TORCH_DIST_USE_NCCL2=1` to make `"nccl"` resolve to it. The explicit `nccl-legacy` name always selects the established implementation, and `nccl-lazy` is a variant of `nccl2` that creates a communicator per peer on first use rather than up front.

Measured on an idle 8x H200 node with PyTorch 2.14.0, CUDA 13.0 and NCCL 2.30.7, a 1GiB `all_reduce` landed between 458 and 466GBps `busbw` under both, and repeats of a single implementation varied by as much as the gap between the two - so these runs show no throughput difference. Both issue the same NCCL collectives.

The measurable difference was memory. After `init_process_group` and the first `dist.barrier`, rank 0's accelerator held 1.56GiB under `nccl` and 5.16GiB under `nccl2` - reproduced across runs, and unchanged by whether `device_id` was passed. So don't switch expecting faster collectives, and measure the memory cost on your own topology before adopting it. What `nccl2` offers instead is control over the communicator's lifetime: subgroups built at `new_group` time rather than at their first collective, and - through APIs the release marks as unstable as of 2.14 - a group that can be rebuilt in place after a rank dies instead of requiring a restart.

`nccl-lazy` is for when each rank talks to only a few peers, as in [Pipeline Parallelism](../../training/model-parallelism/README.md#pipeline-parallelism), since a communicator that is never used is never built. It does not lower peak memory for a group that runs collectives from the first step, because that communicator gets built either way.

Reference: [PyTorch 2.14 release blog](https://pytorch.org/blog/pytorch-2-14-release-blog/).


#### Memory fragmentation

As the model allocates and frees tensors, the GPU memory could fragment. That is there could be enough free memory to allocate, say, 1GiB of contiguous memory, but it could be available in 100s of small segments spread out through the memory and thus even though the memory is available it can't be used unless very small allocations are made.

Environment variable `PYTORCH_ALLOC_CONF` comes to help and allows you to replace the default memory allocation mechanisms with more efficient ones. For more information see [Memory management](https://docs.pytorch.org/docs/stable/notes/cuda.html#memory-management). I found `PYTORCH_ALLOC_CONF=expandable_segments:True` to be extremely helpful when the code performs a lot of tensor reshaping, which would normally massively fragment the GPU memory.


<a id="host-memory-allocator-glibc-jemalloc-and-tcmalloc"></a>

### Host memory allocator

[Memory fragmentation](#memory-fragmentation) above is about PyTorch's caching allocator for accelerator memory, and [pinned CPU memory](#pinned-cpu-memory-is-rounded-up-to-a-power-of-2) below about its caching allocator for pinned CPU memory. Most other host memory - CPU tensors that aren't pinned, numpy arrays, the temporary buffers of the `DataLoader` workers - comes from the C library's allocator, which on x86-64 Linux is glibc's `malloc` unless you replace it. The exception is the shared memory through which the `DataLoader` workers pass each batch to the main process: it doesn't come from `malloc`.

This section benchmarks 4 replacements for glibc's `malloc`:

1. [jemalloc](https://github.com/jemalloc/jemalloc): built to limit fragmentation and to scale across many threads.
2. [gperftools TCMalloc](https://github.com/gperftools/gperftools): serves small allocations from a per-thread cache, without a lock when the cache holds a free block of the right size.
3. [Google TCMalloc](https://github.com/google/tcmalloc): Google's current TCMalloc, which shares its origin with gperftools TCMalloc but is a separate project.
4. [mimalloc](https://github.com/microsoft/mimalloc): Microsoft's allocator, which keeps many small lists of free blocks to reduce fragmentation and spread out contention between threads.

#### Installing and preloading jemalloc

On Ubuntu install jemalloc with:

```bash
sudo apt install libjemalloc2
```

[`LD_PRELOAD`](https://github.com/stas00/the-art-of-debugging/tree/master/compiled-programs#ld_preload) loads a library ahead of all others, so its `malloc` and `free` replace glibc's in the process, in the `DataLoader` workers it forks, and in the ranks a launcher starts with the same environment.

Thus preload jemalloc when launching the training, here with the x86-64 library path:

```bash
LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libjemalloc.so.2 python train.py
```

A wrong path doesn't stop the training: the dynamic loader prints `ERROR: ld.so: object ... cannot be preloaded ... ignored.` and the training runs on glibc's `malloc`. To check the path before launching, preload it into `grep`, which then lists jemalloc's lines in its own memory map, or none if it didn't load:

```bash
LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libjemalloc.so.2 grep jemalloc /proc/self/maps
```
jemalloc gradually returns freed memory to the operating system, at a pace set by `dirty_decay_ms` (10 seconds by default) and `muzzy_decay_ms`. Touching returned memory again can cost a page fault per page. Setting both to -1 turns the returning off, which can grow the resident memory. The tables below call this setting "jemalloc, decay off":

```bash
LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libjemalloc.so.2 MALLOC_CONF=dirty_decay_ms:-1,muzzy_decay_ms:-1 python train.py
```

#### Installing and preloading gperftools TCMalloc

On Ubuntu 24.04 install gperftools TCMalloc with:

```bash
sudo apt install libtcmalloc-minimal4t64
```

On Ubuntu 22.04 the package is `libtcmalloc-minimal4`.

`LD_PRELOAD` loads a library ahead of all others, so its `malloc` and `free` replace glibc's in the process, in the `DataLoader` workers it forks, and in the ranks a launcher starts with the same environment.

Thus preload TCMalloc when launching the training, here with the x86-64 library path:

```bash
LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libtcmalloc_minimal.so.4 python train.py
```

#### Building Google's TCMalloc

Google's TCMalloc has no Ubuntu package. [Bazelisk](https://github.com/bazelbuild/bazelisk) can build it into a shared library to preload, here at the commit tested below, from the directory you launch the training from:

```bash
git clone https://github.com/google/tcmalloc
cd tcmalloc && git checkout e3ad930 && mkdir preload
cat > preload/BUILD.bazel <<'EOF'
load("@rules_cc//cc:cc_binary.bzl", "cc_binary")
cc_binary(
    name = "libtcmalloc_google.so",
    linkshared = True,
    deps = ["//tcmalloc"],
)
EOF
bazelisk build -c opt //preload:libtcmalloc_google.so
cd ..
LD_PRELOAD=$PWD/tcmalloc/bazel-bin/preload/libtcmalloc_google.so python train.py
```

Google's TCMalloc keeps a cache per logical CPU only if it can register the kernel's restartable sequences (rseq) itself. glibc 2.35 and newer registers them first, so TCMalloc falls back to per-thread caches unless `GLIBC_TUNABLES=glibc.pthread.rseq=0` leaves rseq to it ([tcmalloc issue 144](https://github.com/google/tcmalloc/issues/144)). The tables below use the default, per-thread mode.

#### Installing and preloading mimalloc

The tables below use mimalloc 3.7.3, built from source:

```bash
git clone --branch v3.7.3 --depth 1 https://github.com/microsoft/mimalloc
cmake -S mimalloc -B mimalloc/build -DCMAKE_BUILD_TYPE=Release
cmake --build mimalloc/build -j
LD_PRELOAD=$PWD/mimalloc/build/libmimalloc.so python train.py
```

Ubuntu 24.04 packages the older mimalloc 2.1.2, which by default returns freed memory to the operating system after 10ms. `MIMALLOC_PURGE_DELAY=-1` turns that off:

```bash
sudo apt install libmimalloc2.0
LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libmimalloc.so.2 MIMALLOC_PURGE_DELAY=-1 python train.py
```

#### Benchmark setup

Three benchmarks were each run under glibc, jemalloc, jemalloc with decay off, gperftools TCMalloc, Google TCMalloc and mimalloc:

1. `DataLoader`, no GPU: 12 workers. Each worker decompresses a synthetic image to 2.1MB, crops it to 768x768, flips every other one and converts it to float32. 64 images make a batch, and the main process sums each batch. 200 batches.
2. Eager GPU work on 1 GPU, with many small ops. Each run is the median of 3 timed passes after a warmup:
   - decode: a model of Llama-3.1-8B's shape with random weights, bf16, batch 1. After a 128-token prompt, 256 tokens are decoded one at a time with a key-value (KV) cache; only the decoding is timed. Reported in ms per token.
   - tiny ops: forward and backward of 4 elementwise ops and a sum on 1024-element tensors, 20,000 iterations. Reported in µs per iteration.
3. Training step with the optimizer offloaded to the CPU: DeepSpeed ZeRO-2 with `offload_optimizer` on the CPU (pinned), a model of Llama-3.1-8B's shape with random weights, bf16, activation checkpointing, 1 sequence of 32Ki tokens per GPU, 8 GPUs, one process (rank) per GPU, `OMP_NUM_THREADS=12` per rank.

The benchmarks: [loader-bench.py](benchmarks/host-allocator/loader-bench.py), [launch-bench.py](benchmarks/host-allocator/launch-bench.py) for both eager GPU runs, and [offload-bench.py](benchmarks/host-allocator/offload-bench.py).

Every test node has two CPU sockets, each one NUMA node. Every benchmark process in the tables below was bound to one socket's CPU cores, as [NUMA affinity](#numa-affinity) recommends: the `DataLoader` and eager benchmarks to GPU 0's socket, and each rank of the training step to its own GPU's. Memory used the default policy, which prefers the NUMA node where a page is first touched. [What NUMA binding is worth](#what-numa-binding-is-worth) compares bound and unbound runs.

The benchmarks ran on two x86_64 CPU types, Intel Xeon Platinum 8488C and 8559C. All the nodes ran Ubuntu 24.04 with glibc 2.39, jemalloc 5.3.0, gperftools TCMalloc 2.15, Google TCMalloc at commit `e3ad930` and mimalloc 3.7.3.

Every allocator ran 3 times per benchmark, 6 times for the training step on the Xeon 8559C, with the allocators interleaved.

The two CPU types came with different GPUs, so compare the allocators within one row only. The allocator columns show the median of the runs. The % after each median, computed before rounding, shows how much better (+) or worse (-) the allocator did than glibc, whether the metric is better higher (images/sec) or lower (time, memory, page faults).

#### `DataLoader` results

In this table:

- images/sec: over the last 190 of the 200 batches, worker shutdown included.
- workers' kernel CPU: the time the CPU spent in the kernel on behalf of the 12 workers, summed over the whole run, warmup included; it includes handling the page faults.
- workers' page faults: the 12 workers' minor page faults, summed over the whole run.
- peak worker memory: the highest peak resident memory of any worker.

| Metric                         | CPU        | glibc |      jemalloc | jemalloc,<br>decay off | gperftools<br>TCMalloc | Google<br>TCMalloc |      mimalloc |
| :----------------------------- | :--------- | ----: | ------------: | ---------------------: | ---------------------: | -----------------: | ------------: |
| images/sec                     | Xeon 8488C |   564 |   561 (-0.5%) |            579 (+2.6%) |            582 (+3.3%) |        584 (+3.5%) |   583 (+3.4%) |
|                                | Xeon 8559C |   577 |   572 (-0.8%) |            594 (+2.9%) |            606 (+5.1%) |        596 (+3.2%) |   601 (+4.2%) |
| workers' kernel CPU, secs      | Xeon 8488C |  59.5 |  62.4 (-4.8%) |          43.9 (+26.2%) |          44.0 (+26.0%) |      43.6 (+26.7%) | 43.5 (+27.0%) |
|                                | Xeon 8559C |  60.9 |  62.8 (-3.3%) |          46.8 (+23.1%) |          44.8 (+26.3%) |      47.0 (+22.8%) | 46.0 (+24.4%) |
| workers' page faults, millions | Xeon 8488C |  29.6 | 33.1 (-11.8%) |           26.7 (+9.8%) |          25.9 (+12.5%) |      25.1 (+15.3%) | 22.8 (+22.8%) |
|                                | Xeon 8559C |  29.4 | 33.2 (-13.1%) |           26.6 (+9.7%) |          26.0 (+11.5%) |      25.8 (+12.2%) | 22.7 (+22.8%) |
| peak worker memory, MiB        | Xeon 8488C |  1688 |  1690 (-0.1%) |           1725 (-2.2%) |           1692 (-0.3%) |       1709 (-1.3%) |  1759 (-4.2%) |
|                                | Xeon 8559C |  1693 |  1695 (-0.1%) |           1704 (-0.6%) |           1699 (-0.3%) |       1714 (-1.3%) |  1760 (-4.0%) |

Notes:

- jemalloc with decay off, both TCMallocs and mimalloc are clearly faster than glibc here, and plain jemalloc is slower.
- mimalloc had the fewest page faults but the most worker memory.
- In separate unbound runs, Ubuntu's mimalloc 2.1.2 matched 3.7.3's images/sec with `MIMALLOC_PURGE_DELAY=-1`. Without it, 2.1.2 was slower, most of all on the Xeon 8488C.

#### Eager GPU work results

| Metric                 | CPU        | glibc |      jemalloc | jemalloc,<br>decay off | gperftools<br>TCMalloc | Google<br>TCMalloc |      mimalloc |
| :--------------------- | :--------- | ----: | ------------: | ---------------------: | ---------------------: | -----------------: | ------------: |
| decode, ms/token       | Xeon 8488C | 17.54 | 17.21 (+1.9%) |          17.10 (+2.5%) |          16.94 (+3.4%) |      17.16 (+2.1%) | 16.46 (+6.2%) |
|                        | Xeon 8559C | 17.06 | 16.60 (+2.7%) |          16.77 (+1.7%) |          16.63 (+2.5%) |      17.44 (-2.2%) | 16.20 (+5.0%) |
| tiny ops, µs/iteration | Xeon 8488C | 134.1 | 131.2 (+2.1%) |          130.1 (+3.0%) |          131.4 (+2.0%) |      132.7 (+1.0%) | 131.3 (+2.0%) |
|                        | Xeon 8559C | 129.2 | 124.3 (+3.8%) |          123.7 (+4.2%) |          125.4 (+2.9%) |      132.0 (-2.2%) | 127.2 (+1.5%) |

Notes:

- jemalloc (with or without decay), gperftools TCMalloc and mimalloc are faster than glibc on both CPU types; Google TCMalloc is not consistently faster.
- mimalloc led on decoding; jemalloc with decay off led on the tiny ops.

#### Offloaded-optimizer training step results

In this table, the step time is each rank's median over steps 11-20, and the host memory each rank's peak resident memory, both the largest of the 8 ranks.

| Metric                    | CPU        | glibc |     jemalloc | jemalloc,<br>decay off | gperftools<br>TCMalloc | Google<br>TCMalloc |     mimalloc |
| :------------------------ | :--------- | ----: | -----------: | ---------------------: | ---------------------: | -----------------: | -----------: |
| step, ms                  | Xeon 8488C |  7512 | 7508 (+0.1%) |           7521 (-0.1%) |           7526 (-0.2%) |       7503 (+0.1%) | 7492 (+0.3%) |
|                           | Xeon 8559C |  4405 | 4412 (-0.2%) |            4406 (0.0%) |           4409 (-0.1%) |       4410 (-0.1%) | 4398 (+0.2%) |
| host memory per rank, GiB | Xeon 8488C |  20.5 | 20.4 (+0.4%) |           22.3 (-8.8%) |           20.8 (-1.4%) |       21.3 (-4.0%) | 20.8 (-1.5%) |
|                           | Xeon 8559C |  21.1 | 20.9 (+1.0%) |           22.9 (-8.4%) |           22.4 (-6.2%) |       21.6 (-2.4%) | 21.4 (-1.1%) |

Notes:

- With the ranks bound, the allocator made little difference to the step time. Binding the ranks mattered far more: see [What NUMA binding is worth](#what-numa-binding-is-worth).
- Google TCMalloc aborted at exit in the bound Xeon 8488C runs, after the step was measured. In separate unbound runs, its per-CPU mode crashed or hung in some runs on both CPU types. The other allocators ran cleanly.

#### Transparent huge pages

Linux can back a process's memory with 2MiB huge pages instead of 4KiB pages: one page fault and one entry in the TLB (translation lookaside buffer, the CPU's cache of address translations) then cover 512 times more memory. Transparent huge pages (THP) do this without any change to the program. One of three settings decides which anonymous memory (the heap and other memory not backed by a file) may get them:

1. `always`: all of it.
2. `madvise`: only memory the program marks with `madvise(MADV_HUGEPAGE)`.
3. `never`: none.

To see the setting:

```bash
cat /sys/kernel/mm/transparent_hugepage/enabled
```

The bracketed word is the setting in force, e.g. `always [madvise] never`. The test nodes in [Benchmark setup](#benchmark-setup) ran `madvise`, so the allocator tables were measured under `madvise`. Changing the setting takes root:

```bash
echo always | sudo tee /sys/kernel/mm/transparent_hugepage/enabled
```

A huge page needs a free 2MiB block of memory. When the page cache (file data the kernel keeps in memory) has filled most of memory and left the free memory in small pieces, the kernel has to compact memory, moving 4KiB pages to free a 2MiB block. A second setting, in `/sys/kernel/mm/transparent_hugepage/defrag`, decides who waits for compaction. Under the kernel's default, `madvise`, which the test nodes also ran, a process waits only for memory it marked with `MADV_HUGEPAGE`; other memory gets 4KiB pages when no huge page is already free.

The three benchmarks of [Benchmark setup](#benchmark-setup) ran under each setting, on a clean host and on a fragmented one. The test nodes run in containers that can't write the setting, so the host stayed at `madvise` and each run set its own:

- `never`: `prctl(PR_SET_THP_DISABLE)` in a launcher, which the process and its children inherit.
- `always`: a preloaded library that marks with `MADV_HUGEPAGE` every anonymous mapping of 2MiB or more, every `mremap` to 2MiB or more and every growth of the heap, and `GLIBC_TUNABLES=glibc.malloc.hugetlb=1`, with which glibc's `malloc` marks its own heap. Unlike a real `always`, the marked memory waits for compaction, so on the fragmented host the `always` columns show the cost for a program that marks its large mappings.
- Fragmented host: before each run, sparse scratch files are read into the page cache and every other 4KiB page of them is dropped, until no NUMA node has more than 1GiB free in blocks of 2MiB or more. The benchmarks ran in the order of the tables, `DataLoader` first, so each found memory as the earlier ones left it. A clean host had no fill.

In the tables below, each cell is the median of at least 3 runs on a clean host and at least 6 on the fragmented host. The `never` and `always` cells show in parentheses the change against the `madvise` median with the same allocator, CPU and host condition; + is better and - is worse. In time and memory tables, -100% means twice the `madvise` value.

The `DataLoader` benchmark's images/sec:

| Allocator              | CPU        | madvise,<br>clean host | never,<br>clean host | always,<br>clean host | madvise,<br>fragmented host | never,<br>fragmented host | always,<br>fragmented host |
| :--------------------- | :--------- | ---------------------: | -------------------: | --------------------: | --------------------------: | ------------------------: | -------------------------: |
| glibc                  | Xeon 8488C |                    571 |          542 (-5.0%) |           574 (+0.6%) |                         518 |               537 (+3.6%) |               415 (-19.9%) |
|                        | Xeon 8559C |                    581 |          550 (-5.3%) |           579 (-0.3%) |                         578 |               548 (-5.2%) |                585 (+1.3%) |
| jemalloc               | Xeon 8488C |                    561 |          541 (-3.6%) |           567 (+1.1%) |                         485 |               531 (+9.6%) |                447 (-7.7%) |
|                        | Xeon 8559C |                    569 |          547 (-3.8%) |           584 (+2.6%) |                         556 |               533 (-4.2%) |                573 (+3.0%) |
| jemalloc,<br>decay off | Xeon 8488C |                    582 |          574 (-1.3%) |           588 (+1.0%) |                         580 |               572 (-1.4%) |                591 (+1.9%) |
|                        | Xeon 8559C |                    592 |           592 (0.0%) |           592 (+0.1%) |                         600 |               583 (-2.8%) |                611 (+1.9%) |
| gperftools<br>TCMalloc | Xeon 8488C |                    577 |          578 (+0.2%) |            577 (0.0%) |                         584 |               574 (-1.7%) |                585 (+0.2%) |
|                        | Xeon 8559C |                    595 |          593 (-0.4%) |           592 (-0.6%) |                         599 |               584 (-2.5%) |                609 (+1.6%) |
| Google<br>TCMalloc     | Xeon 8488C |                    588 |          574 (-2.2%) |           588 (+0.1%) |                         588 |               570 (-3.0%) |                590 (+0.4%) |
|                        | Xeon 8559C |                    599 |          591 (-1.3%) |           595 (-0.7%) |                         601 |               579 (-3.7%) |                610 (+1.4%) |
| mimalloc               | Xeon 8488C |                    581 |          577 (-0.6%) |           579 (-0.2%) |                         588 |               572 (-2.7%) |                587 (-0.2%) |
|                        | Xeon 8559C |                    591 |          595 (+0.6%) |           604 (+2.2%) |                         607 |               590 (-2.9%) |                603 (-0.7%) |

The `DataLoader` workers' kernel CPU time, in seconds:

| Allocator              | CPU        | madvise,<br>clean host | never,<br>clean host | always,<br>clean host | madvise,<br>fragmented host | never,<br>fragmented host | always,<br>fragmented host |
| :--------------------- | :--------- | ---------------------: | -------------------: | --------------------: | --------------------------: | ------------------------: | -------------------------: |
| glibc                  | Xeon 8488C |                   56.7 |        70.8 (-25.0%) |          51.3 (+9.4%) |                        96.8 |             69.7 (+28.0%) |             184.8 (-91.0%) |
|                        | Xeon 8559C |                   60.5 |        74.7 (-23.5%) |          58.8 (+2.9%) |                        58.8 |             71.8 (-22.1%) |               53.6 (+9.0%) |
| jemalloc               | Xeon 8488C |                   60.9 |        71.4 (-17.3%) |         54.6 (+10.3%) |                       108.7 |             71.4 (+34.3%) |             179.3 (-64.9%) |
|                        | Xeon 8559C |                   64.3 |        76.3 (-18.7%) |          60.0 (+6.6%) |                        72.1 |              74.5 (-3.4%) |              57.6 (+20.0%) |
| jemalloc,<br>decay off | Xeon 8488C |                   43.3 |         43.6 (-0.8%) |          41.0 (+5.2%) |                        42.7 |              43.5 (-1.7%) |              61.9 (-45.0%) |
|                        | Xeon 8559C |                   47.9 |         49.4 (-3.1%) |          50.4 (-5.2%) |                        44.0 |              45.9 (-4.4%) |               40.7 (+7.6%) |
| gperftools<br>TCMalloc | Xeon 8488C |                   45.5 |         46.5 (-2.1%) |          45.2 (+0.8%) |                        41.0 |              42.6 (-4.1%) |               41.5 (-1.2%) |
|                        | Xeon 8559C |                   48.1 |         49.5 (-3.0%) |          48.2 (-0.3%) |                        42.7 |              45.9 (-7.5%) |               41.3 (+3.2%) |
| Google<br>TCMalloc     | Xeon 8488C |                   46.2 |         49.1 (-6.3%) |          44.3 (+4.2%) |                        43.7 |              45.3 (-3.6%) |              51.2 (-17.2%) |
|                        | Xeon 8559C |                   45.7 |         48.8 (-6.8%) |          47.9 (-4.9%) |                        43.6 |             48.4 (-10.9%) |               43.2 (+0.9%) |
| mimalloc               | Xeon 8488C |                   46.8 |         48.0 (-2.5%) |          46.4 (+0.9%) |                        43.7 |              43.5 (+0.5%) |              52.4 (-19.8%) |
|                        | Xeon 8559C |                   48.5 |         48.8 (-0.6%) |          45.6 (+5.9%) |                        41.0 |             45.5 (-11.0%) |               40.9 (+0.2%) |

Decoding, time per token in ms:

| Allocator              | CPU        | madvise,<br>clean host | never,<br>clean host | always,<br>clean host | madvise,<br>fragmented host | never,<br>fragmented host | always,<br>fragmented host |
| :--------------------- | :--------- | ---------------------: | -------------------: | --------------------: | --------------------------: | ------------------------: | -------------------------: |
| glibc                  | Xeon 8488C |                  18.02 |        18.22 (-1.1%) |         17.06 (+5.3%) |                       18.13 |             18.02 (+0.6%) |              17.08 (+5.8%) |
|                        | Xeon 8559C |                  17.20 |        17.08 (+0.7%) |         16.37 (+4.9%) |                       16.93 |             16.90 (+0.2%) |              16.59 (+2.0%) |
| jemalloc               | Xeon 8488C |                  17.48 |        17.56 (-0.5%) |         16.91 (+3.2%) |                       17.67 |             17.90 (-1.3%) |              16.95 (+4.1%) |
|                        | Xeon 8559C |                  16.62 |        16.65 (-0.2%) |         16.40 (+1.3%) |                       16.87 |             16.52 (+2.1%) |              16.28 (+3.5%) |
| jemalloc,<br>decay off | Xeon 8488C |                  17.64 |        17.42 (+1.2%) |         16.92 (+4.1%) |                       17.61 |             17.70 (-0.5%) |              17.11 (+2.9%) |
|                        | Xeon 8559C |                  16.67 |        16.41 (+1.6%) |         16.17 (+3.0%) |                       16.47 |             16.27 (+1.3%) |              15.87 (+3.7%) |
| gperftools<br>TCMalloc | Xeon 8488C |                  16.91 |        17.00 (-0.5%) |         16.51 (+2.3%) |                       17.02 |             17.08 (-0.3%) |              16.78 (+1.4%) |
|                        | Xeon 8559C |                  16.74 |        16.61 (+0.7%) |         16.47 (+1.6%) |                       16.81 |             16.36 (+2.6%) |              16.01 (+4.7%) |
| Google<br>TCMalloc     | Xeon 8488C |                  17.03 |        17.30 (-1.5%) |         16.27 (+4.5%) |                       17.27 |             17.33 (-0.4%) |              16.50 (+4.4%) |
|                        | Xeon 8559C |                  16.94 |        17.06 (-0.7%) |         16.14 (+4.7%) |                       17.24 |             16.92 (+1.9%) |              16.01 (+7.2%) |
| mimalloc               | Xeon 8488C |                  16.21 |        17.31 (-6.8%) |         16.31 (-0.6%) |                       16.31 |             17.31 (-6.2%) |              16.23 (+0.4%) |
|                        | Xeon 8559C |                  15.89 |        16.77 (-5.6%) |         15.94 (-0.4%) |                       15.98 |             16.60 (-3.9%) |              15.95 (+0.2%) |

Tiny ops, time per iteration in µs:

| Allocator              | CPU        | madvise,<br>clean host | never,<br>clean host | always,<br>clean host | madvise,<br>fragmented host | never,<br>fragmented host | always,<br>fragmented host |
| :--------------------- | :--------- | ---------------------: | -------------------: | --------------------: | --------------------------: | ------------------------: | -------------------------: |
| glibc                  | Xeon 8488C |                  136.9 |        137.4 (-0.4%) |         134.6 (+1.7%) |                       136.3 |              136.3 (0.0%) |              134.6 (+1.2%) |
|                        | Xeon 8559C |                  129.8 |        130.2 (-0.4%) |         125.5 (+3.3%) |                       128.8 |             127.6 (+0.9%) |              126.6 (+1.7%) |
| jemalloc               | Xeon 8488C |                  130.2 |        131.4 (-0.9%) |         129.0 (+0.9%) |                       132.5 |             132.9 (-0.3%) |              130.3 (+1.6%) |
|                        | Xeon 8559C |                  123.1 |        124.2 (-0.9%) |         123.9 (-0.7%) |                       125.3 |             123.8 (+1.2%) |              120.5 (+3.9%) |
| jemalloc,<br>decay off | Xeon 8488C |                  133.8 |        131.4 (+1.8%) |         129.8 (+3.0%) |                       133.2 |             131.3 (+1.4%) |              131.4 (+1.4%) |
|                        | Xeon 8559C |                  124.2 |        124.7 (-0.4%) |         123.1 (+0.9%) |                       125.0 |              124.9 (0.0%) |              121.8 (+2.5%) |
| gperftools<br>TCMalloc | Xeon 8488C |                  130.1 |        130.3 (-0.2%) |         128.5 (+1.2%) |                       129.5 |             129.0 (+0.4%) |              130.0 (-0.4%) |
|                        | Xeon 8559C |                  126.9 |         126.8 (0.0%) |         124.6 (+1.8%) |                       125.1 |             124.5 (+0.4%) |              122.9 (+1.8%) |
| Google<br>TCMalloc     | Xeon 8488C |                  133.3 |        134.4 (-0.8%) |         133.2 (+0.1%) |                       134.5 |             134.3 (+0.1%) |              131.7 (+2.0%) |
|                        | Xeon 8559C |                  130.9 |        130.3 (+0.5%) |         128.4 (+1.9%) |                       130.3 |             129.7 (+0.5%) |              127.0 (+2.5%) |
| mimalloc               | Xeon 8488C |                  130.3 |        134.9 (-3.5%) |         132.3 (-1.5%) |                       130.7 |             133.0 (-1.8%) |              130.0 (+0.5%) |
|                        | Xeon 8559C |                  124.6 |        127.3 (-2.2%) |          124.6 (0.0%) |                       124.6 |             128.0 (-2.7%) |              125.5 (-0.7%) |

The offloaded-optimizer training step time, in ms:

| Allocator              | CPU        | madvise,<br>clean host | never,<br>clean host | always,<br>clean host | madvise,<br>fragmented host | never,<br>fragmented host | always,<br>fragmented host |
| :--------------------- | :--------- | ---------------------: | -------------------: | --------------------: | --------------------------: | ------------------------: | -------------------------: |
| glibc                  | Xeon 8488C |                   7516 |         7511 (+0.1%) |          7508 (+0.1%) |                        7513 |               7511 (0.0%) |               7717 (-2.7%) |
|                        | Xeon 8559C |                   4410 |         4402 (+0.2%) |          4395 (+0.3%) |                        4413 |               4414 (0.0%) |               4725 (-7.1%) |
| jemalloc               | Xeon 8488C |                   7504 |          7507 (0.0%) |          7499 (+0.1%) |                        7512 |              7519 (-0.1%) |               7690 (-2.4%) |
|                        | Xeon 8559C |                   4403 |         4398 (+0.1%) |          4393 (+0.2%) |                        4415 |              4409 (+0.1%) |               4694 (-6.3%) |
| jemalloc,<br>decay off | Xeon 8488C |                   7512 |         7503 (+0.1%) |          7503 (+0.1%) |                        7503 |              7508 (-0.1%) |               7638 (-1.8%) |
|                        | Xeon 8559C |                   4441 |         4450 (-0.2%) |          4450 (-0.2%) |                        4428 |              4425 (+0.1%) |               4595 (-3.8%) |
| gperftools<br>TCMalloc | Xeon 8488C |                   7522 |         7518 (+0.1%) |          7499 (+0.3%) |                        7512 |              7522 (-0.1%) |               7729 (-2.9%) |
|                        | Xeon 8559C |                   4453 |         4450 (+0.1%) |          4450 (+0.1%) |                        4427 |              4424 (+0.1%) |               4535 (-2.5%) |
| Google<br>TCMalloc     | Xeon 8488C |                   7508 |         7522 (-0.2%) |          7516 (-0.1%) |                        7532 |              7526 (+0.1%) |               7857 (-4.3%) |
|                        | Xeon 8559C |                   4407 |         4411 (-0.1%) |          4404 (+0.1%) |                        4423 |               4422 (0.0%) |               4783 (-8.1%) |
| mimalloc               | Xeon 8488C |                   7496 |         7524 (-0.4%) |          7520 (-0.3%) |                        7606 |              7522 (+1.1%) |               7813 (-2.7%) |
|                        | Xeon 8559C |                   4423 |         4419 (+0.1%) |          4419 (+0.1%) |                        4485 |              4420 (+1.5%) |               4545 (-1.3%) |

Host memory per rank in the offloaded-optimizer step, in GiB:

| Allocator              | CPU        | madvise,<br>clean host | never,<br>clean host | always,<br>clean host | madvise,<br>fragmented host | never,<br>fragmented host | always,<br>fragmented host |
| :--------------------- | :--------- | ---------------------: | -------------------: | --------------------: | --------------------------: | ------------------------: | -------------------------: |
| glibc                  | Xeon 8488C |                   20.5 |          20.5 (0.0%) |          20.7 (-0.7%) |                        20.5 |               20.5 (0.0%) |               20.7 (-0.7%) |
|                        | Xeon 8559C |                   21.1 |          21.1 (0.0%) |          21.2 (-0.3%) |                        21.1 |               21.1 (0.0%) |               21.2 (-0.3%) |
| jemalloc               | Xeon 8488C |                   20.4 |          20.4 (0.0%) |          20.9 (-2.3%) |                        20.4 |               20.4 (0.0%) |               20.9 (-2.3%) |
|                        | Xeon 8559C |                   20.9 |          20.9 (0.0%) |          21.4 (-2.3%) |                        20.9 |               20.9 (0.0%) |               21.4 (-2.3%) |
| jemalloc,<br>decay off | Xeon 8488C |                   22.3 |          22.3 (0.0%) |          22.8 (-2.2%) |                        22.3 |               22.3 (0.0%) |               22.8 (-2.2%) |
|                        | Xeon 8559C |                   22.9 |          22.9 (0.0%) |          23.4 (-2.2%) |                        22.9 |               22.9 (0.0%) |               23.4 (-2.3%) |
| gperftools<br>TCMalloc | Xeon 8488C |                   22.1 |         20.8 (+6.0%) |          20.8 (+6.0%) |                        21.5 |              22.1 (-3.1%) |               20.8 (+3.0%) |
|                        | Xeon 8559C |                   22.4 |          22.4 (0.0%) |          22.5 (-0.1%) |                        22.4 |               22.4 (0.0%) |               22.5 (-0.1%) |
| Google<br>TCMalloc     | Xeon 8488C |                   21.2 |         21.2 (+0.2%) |          21.3 (-0.4%) |                        21.2 |              21.2 (-0.1%) |               21.3 (-0.4%) |
|                        | Xeon 8559C |                   21.9 |         21.6 (+1.0%) |          21.7 (+0.7%) |                        21.8 |              22.0 (-1.0%) |               21.7 (+0.1%) |
| mimalloc               | Xeon 8488C |                   20.8 |         20.5 (+1.6%) |           20.8 (0.0%) |                        20.8 |              20.5 (+1.6%) |                20.8 (0.0%) |
|                        | Xeon 8559C |                   21.4 |         21.1 (+1.1%) |           21.4 (0.0%) |                        21.4 |              21.1 (+1.1%) |                21.4 (0.0%) |

Notes:

- mimalloc marks its own memory with `MADV_HUGEPAGE` ([mimalloc](https://github.com/microsoft/mimalloc) `src/prim/unix/prim.c`), so it already has huge pages under `madvise`. On a clean host, `always` changes little for mimalloc, and `never` takes its huge pages away.
- On a clean host, `never` costs glibc and plain jemalloc `DataLoader` throughput, with more kernel CPU time in the workers, and costs mimalloc decoding time.
- On a clean host, `always` cuts decoding time for every allocator but mimalloc.
- On the fragmented host, the offloaded step's first step, which the tables leave out, stalled on compaction in some `always` runs with every allocator: the slowest took 19-87 s, depending on allocator and CPU, against at most 11 s under `madvise`. mimalloc took up to 48 s under `madvise` too.
- numpy marks each new buffer of 4MiB or more with `MADV_HUGEPAGE` ([numpy](https://github.com/numpy/numpy/blob/v2.3.5/numpy/_core/src/multiarray/alloc.c#L97-L110)), and the `DataLoader` benchmark's float32 images, 6.75MiB each, qualify. glibc and plain jemalloc return freed memory, so their workers keep asking for new huge pages.
- On the fragmented host, some `DataLoader` runs under `madvise` and `always` stalled on compaction. Across all fragmented-host `DataLoader` runs, here and in the numpy table below, images/sec fell from the fastest run with the same CPU, allocator and setting by up to:
  - on the Xeon 8488C: 66% with plain jemalloc, 63% with glibc, 14% with Google TCMalloc, 12% with mimalloc
  - on the Xeon 8559C: 36% with plain jemalloc, 33% with glibc
  - with every other allocator and CPU: 8%

  Under `never`, runs hardly stalled, and images/sec stayed within about 3% of the fastest run, or about 9% with plain jemalloc, whose slow runs did not stall on compaction.
- How many `madvise` runs stall varies, so a `madvise` median, and the sign of the `never` cell against it, can change from one set of runs to another.
- gperftools TCMalloc's peak host memory on the Xeon 8488C landed on one of two levels, about 6% apart, from run to run: the +6.0% cells compare the two levels, and on the fragmented host the `madvise` median falls between them.

Setting `NUMPY_MADVISE_HUGEPAGE=0` before numpy is imported turns its marking off for that process and its children, such as the `DataLoader` workers, without root. The `DataLoader` benchmark alone on the fragmented host; images/sec, each cell the median of 12 interleaved runs, with the change against `madvise` in parentheses:

| Allocator              | CPU        | madvise | never       | always       | madvise,<br>numpy marking off |
| :--------------------- | :--------- | ------: | ----------: | -----------: | ----------------------------: |
| glibc                  | Xeon 8488C |     562 | 535 (-4.8%) |  563 (+0.1%) |                   535 (-4.9%) |
|                        | Xeon 8559C |     574 | 546 (-4.9%) | 504 (-12.2%) |                   547 (-4.6%) |
| jemalloc               | Xeon 8488C |     554 | 534 (-3.8%) |  532 (-4.1%) |                   529 (-4.5%) |
|                        | Xeon 8559C |     531 | 541 (+1.9%) |  524 (-1.2%) |                   540 (+1.8%) |
| jemalloc,<br>decay off | Xeon 8488C |     581 | 572 (-1.4%) |  588 (+1.4%) |                   571 (-1.6%) |
|                        | Xeon 8559C |     602 | 587 (-2.4%) |  611 (+1.6%) |                   591 (-1.8%) |
| gperftools<br>TCMalloc | Xeon 8488C |     581 | 575 (-1.1%) |  585 (+0.7%) |                   573 (-1.5%) |
|                        | Xeon 8559C |     601 | 590 (-1.8%) |  606 (+0.8%) |                   591 (-1.7%) |
| Google<br>TCMalloc     | Xeon 8488C |     590 | 571 (-3.2%) |  590 (+0.1%) |                   577 (-2.2%) |
|                        | Xeon 8559C |     601 | 584 (-2.8%) |  605 (+0.6%) |                   588 (-2.2%) |
| mimalloc               | Xeon 8488C |     587 | 575 (-1.9%) |  588 (+0.2%) |                    587 (0.0%) |
|                        | Xeon 8559C |     607 | 588 (-3.1%) |  607 (+0.1%) |                    607 (0.0%) |

With numpy's marking off, every allocator but mimalloc ran at about its `never` speed, with no compaction stalls; mimalloc marks its own memory, so it keeps its huge pages and its `madvise` speed.

PyTorch can mark its own CPU allocations of 2MiB or more with `MADV_HUGEPAGE` under `madvise`, with `THP_MEM_ALLOC_ENABLE=1` ([PyTorch](https://github.com/pytorch/pytorch/blob/main/c10/core/impl/alloc_cpu.cpp)). Against separate clean-host `madvise` runs without it:

| Allocator              | CPU        | `DataLoader`<br>images/sec | with<br>switch | Decoding<br>ms per token | with<br>switch | Tiny ops<br>µs per iteration | with<br>switch | Offloaded<br>step, ms | with<br>switch |
| :--------------------- | :--------- | -------------------------: | -------------: | -----------------------: | -------------: | ---------------------------: | -------------: | --------------------: | -------------: |
| glibc                  | Xeon 8488C |                        568 |    569 (+0.2%) |                    17.33 |  17.83 (-2.9%) |                        134.3 |  135.7 (-1.0%) |                  7510 |    7508 (0.0%) |
|                        | Xeon 8559C |                        579 |     579 (0.0%) |                    17.13 |  17.11 (+0.1%) |                        128.7 |  128.1 (+0.5%) |                  4390 |   4399 (-0.2%) |
| jemalloc               | Xeon 8488C |                        561 |    564 (+0.4%) |                    17.10 |   17.11 (0.0%) |                        130.4 |  130.6 (-0.1%) |                  7500 |    7496 (0.0%) |
|                        | Xeon 8559C |                        567 |    571 (+0.6%) |                    16.73 |  16.22 (+3.1%) |                        122.8 |  122.0 (+0.6%) |                  4397 |   4413 (-0.4%) |
| jemalloc,<br>decay off | Xeon 8488C |                        583 |     583 (0.0%) |                    17.19 |  17.40 (-1.2%) |                        131.3 |  132.0 (-0.5%) |                  7502 |   7498 (+0.1%) |
|                        | Xeon 8559C |                        588 |    590 (+0.4%) |                    16.26 |  16.23 (+0.2%) |                        123.8 |  122.6 (+1.0%) |                  4445 |   4449 (-0.1%) |
| gperftools<br>TCMalloc | Xeon 8488C |                        576 |    580 (+0.8%) |                    17.08 |  16.90 (+1.1%) |                        133.6 |  131.2 (+1.8%) |                  7519 |   7523 (-0.1%) |
|                        | Xeon 8559C |                        593 |    589 (-0.8%) |                    16.16 |  16.35 (-1.2%) |                        124.5 |  128.1 (-2.9%) |                  4445 |   4448 (-0.1%) |
| Google<br>TCMalloc     | Xeon 8488C |                        584 |    583 (-0.1%) |                    17.16 |  17.39 (-1.4%) |                        140.6 |  134.5 (+4.4%) |                  7526 |   7511 (+0.2%) |
|                        | Xeon 8559C |                        600 |    599 (-0.1%) |                    16.57 |  16.47 (+0.6%) |                        130.4 |  129.4 (+0.8%) |                  4409 |   4404 (+0.1%) |
| mimalloc               | Xeon 8488C |                        577 |    572 (-0.8%) |                    16.13 |  16.11 (+0.2%) |                        132.3 |  131.1 (+0.9%) |                  7504 |    7503 (0.0%) |
|                        | Xeon 8559C |                        602 |    596 (-0.9%) |                    15.74 |  15.65 (+0.5%) |                        123.0 |  127.5 (-3.7%) |                  4426 |   4420 (+0.1%) |

The switch gave no consistent speedup: images/sec and the step move less than 1%, and decoding and the tiny ops go either way.

On the fragmented host, against interleaved runs without the switch:

| Allocator              | CPU        | `DataLoader`<br>images/sec | with<br>switch | Decoding<br>ms per token | with<br>switch | Tiny ops<br>µs per iteration | with<br>switch | Offloaded<br>step, ms | with<br>switch |
| :--------------------- | :--------- | -------------------------: | -------------: | -----------------------: | -------------: | ---------------------------: | -------------: | --------------------: | -------------: |
| glibc                  | Xeon 8488C |                        563 |    542 (-3.7%) |                    17.99 |  17.91 (+0.4%) |                        135.4 |  135.7 (-0.2%) |                  7493 |   7659 (-2.2%) |
|                        | Xeon 8559C |                        576 |    577 (+0.2%) |                    17.34 |  17.02 (+1.8%) |                        130.0 |   129.9 (0.0%) |                  4411 |   4705 (-6.7%) |
| jemalloc               | Xeon 8488C |                        544 |    545 (+0.4%) |                    17.47 |  18.02 (-3.2%) |                        132.1 |  131.5 (+0.4%) |                  7492 |   7742 (-3.3%) |
|                        | Xeon 8559C |                        568 |    558 (-1.7%) |                    16.82 |  16.62 (+1.2%) |                        126.2 |  123.8 (+1.9%) |                  4424 |   4697 (-6.2%) |
| jemalloc,<br>decay off | Xeon 8488C |                        583 |    577 (-1.0%) |                    17.60 |  17.35 (+1.4%) |                        130.9 |  129.6 (+1.0%) |                  7493 |   7647 (-2.0%) |
|                        | Xeon 8559C |                        603 |    602 (-0.1%) |                    17.98 |  17.25 (+4.0%) |                        123.6 |  122.8 (+0.7%) |                  4430 |   4552 (-2.8%) |
| gperftools<br>TCMalloc | Xeon 8488C |                        584 |    583 (-0.1%) |                    17.79 |  17.17 (+3.5%) |                        131.8 |  130.4 (+1.0%) |                  7486 |   7609 (-1.6%) |
|                        | Xeon 8559C |                        598 |    599 (+0.1%) |                    17.10 |  17.11 (-0.1%) |                        124.2 |  124.4 (-0.1%) |                  4448 |   4509 (-1.4%) |
| Google<br>TCMalloc     | Xeon 8488C |                        587 |    586 (-0.2%) |                    17.88 |  17.78 (+0.5%) |                        135.9 |  135.5 (+0.3%) |                  7478 |   7793 (-4.2%) |
|                        | Xeon 8559C |                        603 |    605 (+0.3%) |                    17.04 |  16.91 (+0.7%) |                        131.1 |  130.4 (+0.5%) |                  4456 |   4495 (-0.9%) |
| mimalloc               | Xeon 8488C |                        588 |    583 (-1.0%) |                    16.75 |  16.82 (-0.4%) |                        132.2 |  131.4 (+0.6%) |                  7692 |   7645 (+0.6%) |
|                        | Xeon 8559C |                        600 |    603 (+0.5%) |                    15.84 |  15.92 (-0.5%) |                        125.7 |  125.0 (+0.6%) |                  4643 |   4613 (+0.6%) |

- Large `DataLoader` drops came with compaction stalls, with or without the switch.
- With the switch, offloaded runs got huge pages with every allocator, and nearly all stalled on compaction; without it, only mimalloc's did, as it marks its own memory. Leaving mimalloc out, the first step took up to 51 s with the switch, against 7-10 s in 57 of the 60 runs without it; the other three took 22-23 s. With jemalloc's decay off and the switch, it took 7-9 s.

#### Summary of findings

1. The most consistent effect: jemalloc with decay off, both TCMallocs and mimalloc cut the `DataLoader` workers' kernel CPU time by about a quarter. Their images/sec gains were smaller, 2.6-5.1%.
2. In the eager GPU benchmarks, mimalloc cut the time by up to 6.2%, jemalloc with decay off by up to 4.2% and gperftools TCMalloc by up to 3.4%.
3. With the ranks bound, the allocator made little difference to the offloaded-optimizer step time, while binding each rank to its GPU's socket cut it by 6.6-11.6%. jemalloc with decay off took 8-9% more host memory per rank.

As everywhere else in this book, benchmark your own use case: it should be easy to set an environment variable and see if you get better performance.



### Pinned CPU memory is rounded up to a power of 2

Pinned CPU memory is memory the operating system can't swap out, so the accelerator can copy to and from it directly. PyTorch allocates it for `pin_memory=True`, `tensor.pin_memory()` and `save_on_cpu(pin_memory=True)` from a caching allocator, which keeps freed blocks for reuse and by default rounds every request up to the next power of 2. A request just above a power of 2 gets almost twice what it asked for, e.g. a 1.43GiB tensor takes a 2GiB block. When a training run keeps a lot of data in pinned CPU memory, e.g. [offloaded activation checkpoints](#offloading-the-activation-checkpoints-to-cpu-memory) or the tensors that FSDP2 and DeepSpeed ZeRO offload to CPU memory, up to half of that memory can be wasted, and the node can easily run out of CPU memory.

To appreciate the magnitude of the potential waste, consider offloading the activation checkpoints of Llama-70B at 66Ki tokens per GPU. With PyTorch 2.14.0 on an 8x H200 node we end up with 1280GiB of allocated CPU memory instead of 660GiB: 620GiB of CPU memory wasted. If you also offload the optimizer states (790GiB), the total of 2070GiB (`1280+790`) will hit cpu_oom on a node with 2TB of CPU memory, whereas without the waste the total of 1450GiB (`660+790`) fits just fine and leaves room for an even longer sequence length.

footnote: 660GiB of checkpoints is `66Ki_seqlen*8Ki_hidden*80_layers*2_bytes*8_gpus/1024`, and 790GiB of Adam states is `70.6B_params*12_bytes/1024^3`

DeepSpeed 0.20+ can pin with its own allocator instead, which doesn't round: set `DS_PIN_MEMORY_BACKEND=native`.

On PyTorch 2.14+ you can turn the rounding off before launching the training:

```bash
export PYTORCH_ALLOC_CONF=pinned_max_round_threshold_mb:0
```

`pinned_max_round_threshold_mb` is the size, in MiB, up to which a pinned allocation is still rounded up. Larger allocations get exactly the size requested, and their blocks are still cached for reuse. With 0, no allocation is rounded. If you already set `PYTORCH_ALLOC_CONF`, separate the options with a comma, e.g. `PYTORCH_ALLOC_CONF=expandable_segments:True,pinned_max_round_threshold_mb:0`.

Caveat emptor: with exact sizes a freed block can serve only a request no larger than itself. When the sizes of the pinned allocations change from step to step, e.g. with sequences of varying length, a request can miss the cache, so a new block gets pinned, which is slow, while the freed one stays cached. On PyTorch 2.14.0 a freed 3MiB block followed by a 3.9MiB request left 6.90MiB of pinned memory with the rounding off, against 4MiB with it on. Small buffers, e.g. the pinned batches of the `DataLoader`, lose few bytes to rounding and gain more from reuse, so in some workloads a value slightly above 0 works better: it rounds only the small allocations and keeps the large ones exact. Benchmark your workload with each setting: compare the step time, and the pinned memory that `torch.cuda.host_memory_stats()` reports - `allocated_bytes.current` for how much is held, and `num_host_alloc` for how many blocks were pinned.


### Batch sizes

First, there are usually two batch sizes:

1. micro batch size (MBS), also known as batch size per GPU - this is how many samples a single GPU consumes during a model's single `forward` call.

2. global batch size (GBS) - this is the total amount of samples consumed between two optimizer steps across all participating GPUs.

Model replica is how many GPUs are needed to fit the full model.

- If the model fits into a single GPU a model replica takes 1 GPU. Usually then one can use multiple GPUs to perform  [Data Parallelism](../../training/model-parallelism/README.md#data-parallelism)
- If the model doesn't fit into a single GPU, it'd usually require some sort of sharding technique - it can be
 [Tensor Parallelism](../../training/model-parallelism/README.md#tensor-parallelism) (TP),  [Pipeline Parallelism](../../training/model-parallelism/README.md#pipeline-parallelism) (PP), or [ZeRO Data Parallelism](../../training/model-parallelism/README.md#zero-data-parallelism) (ZeRO-DP).

You can have as many data streams as there are replicas. Which is the same as the value of DP.
- So in the simple case of a model fitting into a single GPU. There are as many data streams as there are GPUs. DP=N_GPUS
- when the model doesn't fit onto a single GPU, then `DP=N_GPUs/(TP*PP)` in the case of 3D parallelism and DP=ZeRO-DP in the case of ZeRO parallelism.

Going back to our global batch size (GBS) it's calculated as:

```
GBS = MBS*DP
```

So if you have 8 GPUs (N_GPUS=8) and your MBS=4 and you do DP you end up with having GBS=32 because:

```
GBS = MBS*DP = 4*8 = 32
```

If you use TP with a degree of 2 (TP=2) and PP with a degree of 2 (PP=2) this means each model replica takes 4 GPUs (`TP*PP`), and thus with N_GPUS=8

```
DP = N_GPUS/(TP*PP) = 8 / (2*2) = 2
```
and now GBS becomes:

```
GBS = MBS*DP = 4*2 = 8
```

If your training setup requires [Gradient Accumulation](#gradient-accumulation), one usually defines the interval of how many steps to wait before performing a gradient accumulation. The term is usually Gradient Accumulation Steps (GAS). If GAS=4 (i.e. sync grads every 4 steps) and TP=1, PP=1 and DP=8:


```
DP = N_GPUS/(TP*PP) = 8 / (1*1) = 8
GBS = MBS*DP*GAS = 4*8*4 = 128
```

Typically you want to make the micro batch size as large as possible so that the GPU memory is close to being full, but not too full.

With large models usually there is not much free GPU memory left to have a large micro batch size, therefore every additional sample you can fit is important.

While it's super important that sequence length and hidden size and various other hyper parameters are high multiples of 2 (64, 128 and higher) to achieve the highest performance, because in most models the batch dimension is flattened with the sequence length dimension during the compute the micro batch size alignment usually has little to no impact on performance.

Therefore if you tried to fit a micro batch size of 8 and it OOM'ed, but 7 fits - use the latter rather than 4. The higher the batch size the more samples you will be able to fit into a single step.

Of course, when using hundreds of GPUs your global batch size may become very large. In that case you might use a smaller micro batch size or use less GPUs or switch to a different form of data parallelism so that the GPUs work more efficiently.




### Gradient Accumulation

The idea behind gradient accumulation is to instead of calculating the gradients for the whole batch at once to do it in smaller steps. The way we do that is to calculate the gradients iteratively in smaller batches by doing a forward and backward pass through the model and accumulating the gradients in the process. When enough gradients are accumulated we run the model's optimization step. This way we can easily increase the overall batch size to numbers that would never fit into the GPU's memory. In turn, however, the added forward and backward passes can slow down the training a bit.

Gradient Accumulation Steps (GAS) is the definition of how many steps are done w/o updating the model weights.

When using Pipeline parallelism a very large Gradient Accumulation is a must to keep the [pipeline's bubble to the minimum](../../training/model-parallelism/README.md#naive-model-parallelism-vertical).

Since the optimizer step isn't performed as often with gradient accumulation there is an additional speed up here as well.

The following benchmarks demonstrate how increasing the gradient accumulation steps improves the overall throughput (20-30% speedup):

- [RTX-3090](https://github.com/huggingface/transformers/issues/14608#issuecomment-1004392537)
- [A100](https://github.com/huggingface/transformers/issues/15026#issuecomment-1005033957)

With [data parallelism](../../training/model-parallelism/README.md#data-parallelism) you can also save on gradient communication. By default PyTorch's `DistributedDataParallel` (DDP) synchronizes gradients on every backward pass. So with GAS=8 you still get 8 rounds of gradient all-reduces per optimizer step. To reduce that to 1 round, wrap both the forward and the backward passes of the first 7 micro-batches in [`no_sync()`](https://docs.pytorch.org/docs/stable/generated/torch.nn.parallel.DistributedDataParallel.html#torch.nn.parallel.DistributedDataParallel.no_sync). The last backward pass then synchronizes the accumulated gradients.

For example, suppose `micro_batches` is a list of 8 equal-sized micro-batches and `loss_fn` averages over the same number of samples in each one.

```python
from contextlib import nullcontext

optimizer.zero_grad()
for i, (x, y) in enumerate(micro_batches):
    context = nullcontext() if i == len(micro_batches) - 1 else ddp_model.no_sync()
    with context:
        loss = loss_fn(ddp_model(x), y) / len(micro_batches)
        loss.backward()
optimizer.step()
```

You only need this in your own training loop: HF Trainer does it for you, and so does Accelerate if you use its `accumulate()` context manager.

The slower the network between the nodes, the more this can improve the training throughput. The actual gain depends on how much [communication overlaps with computation](../../network/exposed-communication.md#data-parallel-patterns-with-gradient-accumulation).


### Gradient Checkpointing

**Gradient Checkpointing** is also known as **Activation Recomputation** and **Activation Checkpointing**.

This methodology is only relevant for training, and not during inference.

Enabling gradient checkpointing allows one to trade training throughput for accelerator memory. When this feature is activated instead of remembering the outputs of, say, transformer blocks until the `backward` pass is done, these outputs are dropped. This frees up huge amounts of accelerator memory. But, of course, a `backward` pass is not possible without having the outputs of `forward` pass, and thus they have to be recalculated.

This, of course, can vary from model to model, but typically one pays with about 20-25% decrease in throughput, but since a huge amount of GPU memory is liberated, one can now increase the batch size per GPU and thus overall improve the effective throughput of the system. In some cases this allows you to double or quadruple the batch size if you were already able to do a small batch size w/o OOM. (Recent papers report as high as 30-40% additional overhead.)

For example, in HF Transformers models you do `model.gradient_checkpointing_enable()` to activate it in your custom Trainer or if you use the HF Trainer then you'd activate it with `--gradient_checkpointing 1`.

Also  check out this the paper: [Reducing Activation Recomputation in Large Transformer Models](https://arxiv.org/abs/2205.05198) which describes a way to avoid most activation recomputations and thus save both memory and compute.

#### Offloading the activation checkpoints to CPU memory

Gradient checkpointing still keeps one tensor per checkpointed layer on the accelerator - the layer's input, from which its `forward` is recomputed. That is `layers x sequence x hidden` elements, which at long sequence lengths becomes the largest part of the activation memory: Qwen3-8B (36 layers, hidden size 4096) at 128Ki tokens in bf16 keeps `36 x 131072 x 4096 x 2` bytes = 36GiB of them.

Since `transformers==5.17` these tensors can be moved to pinned CPU memory during `forward` and brought back for `backward`:

```python
args = TrainingArguments(
    gradient_checkpointing=True,
    gradient_checkpointing_kwargs={"offload": True},
)
```

It wraps the model's checkpoint function in PyTorch's [`save_on_cpu(pin_memory=True)`](https://docs.pytorch.org/docs/stable/autograd.html#torch.autograd.graph.save_on_cpu), so any model that supports gradient checkpointing supports it. The memory profile in [PyTorch memory profiler](../../debug/pytorch.md#pytorch-memory-profiler) shows what it does: with the activation checkpoints offloaded, accelerator memory stays flat through `forward` instead of climbing with each layer, so adding layers no longer adds to it.

Offloading lowers the peak memory usage only if the activation checkpoints are among the tensors held at that peak. If the peak occurs in `backward`, where gradients dominate, the peak barely moves: Qwen3-1.7B at 32Ki tokens frees 3.5GiB after `forward`, yet its peak drops only from 11.13GB to 10.16GB.

There are two costs. The offloaded tensors now sit in CPU memory, which adds up over a node: Llama-70B at a 3M-token sequence split over 32 accelerators with [Arctic Long Sequence Training](../model-parallelism/README.md#arctic-long-sequence-training) needs 915GiB of CPU memory per node for the offloaded activation checkpoints alone. And the copies run on the same CUDA stream as the compute, with no prefetch ahead of `backward`, so each step gets slower.

The 915GiB counts the activation checkpoints at their exact size. By default PyTorch rounds each pinned allocation up to a power of 2, so each accelerator's 1.43GiB per layer takes 2GiB, and the node needs 1280GiB. Sizes that are already a power of 2, like the 1GiB per layer of the Qwen3-8B example above, lose nothing. On PyTorch 2.14+ turn the rounding off before launching the training - [Pinned CPU memory is rounded up to a power of 2](#pinned-cpu-memory-is-rounded-up-to-a-power-of-2) explains the setting, and when a value slightly above 0 works better:

```bash
export PYTORCH_ALLOC_CONF=pinned_max_round_threshold_mb:0
```

footnote: as of 2026-10 this is an inefficient implementation: both copies run on the compute stream, and nothing is prefetched ahead of `backward`. The [`ActivationOffloadManager`](https://github.com/Snowflake-AI-Research/Arctic-Platform/blob/4f50c5bbea3f1ba102daba675bd480796c6dfea5/arctic_platform/model/implementations/gpu/activation_offload.py#L175) of [Arctic Platform](https://github.com/Snowflake-AI-Research/Arctic-Platform) has close to 0 overhead, because it copies on CUDA streams separate from the compute stream, so the copies overlap with compute, and it prefetches each layer's activation checkpoint ahead of its `backward`.

### Memory-efficient optimizers

The most common optimizer is Adam. It and its derivatives all use 8 bytes per param (2x fp32 tensors - one for each momentum), which account for almost half the memory allocation for the model, optimizer and gradients. So at times using other optimizers may save the day, if they successfully train that is. Not all optimizers are suitable for all training tasks.

4-byte optimizers:

- There are optimizers like Adafactor that need only 4 bytes. Same goes for the [LION optimizer](https://arxiv.org/abs/2302.06675).

- `AnyPrecisionAdamW`. Some courageous souls try to do the whole training in BF16 (not mixed precision!), including the optimizer and thus need only 4 bytes per parameter for optim states. See [this work](https://github.com/huggingface/transformers/pull/21312). Hint: this optimizer requires Kahan summation and/or stochastic rounding, see [Revisiting BFloat16 Training (2020)](https://arxiv.org/abs/2010.06192). You need only 8 bytes per parameter for weights, optim states and gradients here! Instead of 18!

2-byte optimizers:

- There are quantized solutions like `bnb.optim.Adam8bit` which uses only 2 bytes instead of 8 (1 byte per momentum).  You can get it from [here](https://github.com/bitsandbytes-foundation/bitsandbytes). Once installed, if you're using HF Trainer, you can enable it on with just passing `--optim adamw_bnb_8bit`!

For speed comparisons see [this benchmark](https://github.com/huggingface/transformers/issues/22101) Speed-wise:`apex`'s `apex.optimizers.FusedAdam` optimizer is so far the fastest implementation of Adam. Since pytorch-2.0 [torch.optim.AdamW](https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html) added support for `fused=True` option, which brings it almost on par with `apex.optimizers.FusedAdam`.

On GPUs made of two dies, such as B200 and B300, the optimizer update can be split so that each die updates half of the parameters, with their optimizer state in its own memory. This cuts the power the update draws, but made no measurable difference to the time of a training step: see [Locality domains](../../compute/accelerator/README.md#locality-domains-gpus-made-of-two-dies).



## Model execution speed

### `forward` vs `backward` Execution Speed

For convolutions and linear layers there are 2x flops in the backward compared to the forward, which generally translates into ~2x slower (sometimes more, because sizes in the backward tend to be more awkward). Activations are usually bandwidth-limited, and it’s typical for an activation to have to read more data in the backward than in the forward (e.g. activation forward reads once, writes once, activation backward reads twice, `gradOutput` and output of the forward, and writes once, `gradInput`).

### Input data affects measured speed

Measured step time depends on the *values* in the tensors, not only on their shapes. High-entropy inputs flip more transistors per cycle, draw more power, and can pull the boost clock down under the same power / thermal envelope that low-entropy or all-zero inputs leave alone - so an identical kernel may complete its compute at different times than on low-entropy or all-zero inputs of the same shape. For a training or inference bench this means: seed the RNG that builds the inputs (`torch.manual_seed(...)`), and feed a realistic distribution rather than zeros. The effect is small when the distribution is held fixed, but it is not zero. Full write-up, including the power and denormal mechanisms and the citations, under [Input data affects measured performance](../../compute/accelerator/benchmarks/README.md#input-data-affects-measured-performance). This is about *timing* conditions; for *numerical* determinism see [Reproducibility](../reproducibility/README.md).


## Vector and matrix size divisibility

The paper, [The Case for Co-Designing Model Architectures with Hardware](https://arxiv.org/abs/2401.14489) investigates the effects of transformer sizing on the underlying hardware. The [associated scripts](https://github.com/EleutherAI/cookbook/tree/main/benchmarks/sizing) allow you to run the benchmarks yourself if you're running on hardware besides NVIDIA V100/A100.

One gets the most efficient performance when batch sizes and input/output neuron counts are divisible by a certain number, which typically starts at 8, but can be much higher as well. That number varies a lot depending on the specific hardware being used and the dtype of the model.

For fully connected layers (which correspond to GEMMs), NVIDIA provides recommendations for [input/output neuron counts]( https://docs.nvidia.com/deeplearning/performance/dl-performance-fully-connected/index.html#input-features) and [batch size](https://docs.nvidia.com/deeplearning/performance/dl-performance-fully-connected/index.html#batch-size).

[Tensor Core Requirements](https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/index.html#requirements-tc) define the multiplier based on the dtype and the hardware. For example, for fp16 a multiple of 8 is recommended, but on A100 it's 64!

For parameters that are small, there is also [Dimension Quantization Effects](https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/index.html#dim-quantization) to consider, this is where tiling happens and the right multiplier can have a significant speedup.

[The Case for Co-Designing Model Architectures with Hardware](https://arxiv.org/abs/2401.14489) provides much greater detail on tile/wave quantization and the number of attention heads, but the highlights are:

### Tile and wave quantization

Notation:

- `a`: Number of attention heads
- `h`: Hidden dimension size
- `s`: Sequence length
- `b`: Microbatch size
- `t`: Tensor-parallel size

First, some background.

NVIDIA GPUs divide the output matrix into regions or tiles as shown in the below figure and schedule them to one of the available streaming multiprocessors (SM) on the GPU (e.g., A100 GPUs have 108 SMs). Each tile or thread block is processed in a Tensor Core, which NVIDIA introduced for fast tensor operations. NVIDIA Tensor Cores are only available for GEMMs with appropriate dimensions. Tensor Cores can be fully utilized when GEMM dimensions `m`, `k`, and `n` are multiples of 16 bytes and 128 bytes for V100 and A100 GPUs, respectively. Since a FP16 element is 2 bytes, this corresponds to dimension sizes that are multiples of 8 and 64 elements, respectively. If these dimension sizes are not possible, Tensor Cores perform better with larger multiples of 2 bytes.

![tiling](images/tiling.png)

There are multiple tile sizes that the kernel can choose from. If the GEMM size does not divide evenly into the tile size, there will be wasted compute, where the thread block must execute fully on the SM, but only part of the output is necessary. This is called the **tile quantization** effect, as the output is quantized into discrete tiles.

Another quantization effect is called **wave quantization**. As the thread blocks are scheduled to SMs, only as many thread blocks as there are SMs may be scheduled at a time - 108 on A100, and 132 on H100/H200 (measured with `torch.cuda.get_device_properties(0).multi_processor_count`, so substitute your own accelerator's count before using any of the numbers here). Taking A100's 108: if 109 thread blocks must be scheduled, two rounds, or waves, of thread blocks must be scheduled to GPU. The first wave will have 108 thread blocks, and the second wave will have 1. The second wave will have almost the same latency as the first, but with a small fraction of the useful compute. As the matrix size increases, the last or tail wave grows. The throughput will increase, until a new wave is required. Then, the throughput will drop.

What this means for transformers, is that for a given ratio of `h/a`, one needs to ensure they're on the crest of a wave. If you're using NVIDIA V100/A100 GPUs, we've already done this work for you in https://arxiv.org/pdf/2401.14489

An example of this for 32 attention heads:

![wave quantization](images/wave-quant.png)

More powers of 2 in `h/a` helps!

On an H200 and a B200 the 16-byte multiple still decides whether a bf16 matmul runs at Tensor Core speed, because it decides which kernel cuBLAS picks. Timed on one GPU with [mamf-finder.py](../../compute/accelerator/benchmarks/mamf-finder.py), an 8192x8192x8192 matmul peaked at 793 TFLOPS on the H200 and 1624 TFLOPS on the B200. A `torch.profiler` trace shows the kernels. With 1 element added to `k` or `n`, cuBLAS fell back to a CUTLASS kernel for Turing's Tensor Cores (`cutlass_75_...`), at 97-133 TFLOPS on the H200 and 126-169 TFLOPS on the B200. With 2 or 4 added it used one for Ampere's (`cutlass_80_...`), at 267-289 and 304-323 TFLOPS. From 8 extra elements, 16 bytes, it picked kernels for the GPU's own generation again (`nvjet_sm90_...` and `nvjet_sm100_...`), and the H200 ran at 758-817 TFLOPS for 8 to 128 extra elements, within 4.5% of 8192.

The B200 lost more, and not from alignment. Timed under the profiler for `n` up to 8704, from 8200 to 8320 cuBLAS picked a kernel with 256x128 tiles instead of the 128x256 tiles it used at 8192, and ran 10-12% below 8192, although at a higher clock. 8352 to 8448 got a third kernel and ran 5-6% below 8192, and from 8480 on cuBLAS picked 8192's kernel again and ran within 2.5% of it. So on the B200 `n` = 8320, a multiple of 128, lost 10%, while 8480, only a multiple of 32, lost 2.5%. Along `k` the kernel stayed the same, and the loss shrank as the extra elements grew: 1306 TFLOPS with 8 of them, 1575 with 16, 1590 with 32 and 1618 with 64.

When one shape runs much slower than its neighbors, check in a profiler trace which kernel cuBLAS picked for it.


### Do more SMs give more TFLOPS?

Take two accelerators identical for a given dtype - same matmul units per SM, same [FMAs](../../compute/accelerator/README.md#how-to-calculate-theoretical-tflops) per clock, same clock - where one has more SMs. Theoretical peak scales linearly with the count, because that is how it is derived - `clock * FMAs_per_clock_cycle_per_compute_unit * 2 * num_compute_units` - and that last term is a fixed multiple of the SM count: 4 Tensor Cores per SM on NVIDIA's Ampere, Hopper and Blackwell, with AMD and Intel counting their own units. Only the fixedness matters here. Achievable throughput does *not* scale linearly, and the gap is wave quantization.

A GEMM decomposes into `C` thread blocks, `C = ceil(m/Tm) * ceil(n/Tn)` for a `Tm x Tn` tile. On `S` SMs that takes `W = ceil(C/S)` waves, and since a wave costs the same whether it is full or not, time is proportional to `W`. So for `S1 < S2` the speedup is not `S2/S1` but:

```
speedup = ceil(C/S1) / ceil(C/S2)
```

gives us a plot, which is a staircase, not a line. For example, B300 has **148** SMs and GB300 **152**, both cut from the 160-SM Blackwell Ultra die. Their SM ratio is `152/148` = **1.027**, and if they ran at the same clock - they don't, see below - the waves would go:

| thread blocks | waves @148 | waves @152 | speedup | what happens                              |
| ------------: | ---------: | ---------: | ------: | :---------------------------------------- |
|           148 |          1 |          1 |  1.000x | one wave on both - 4 SMs idle             |
|           152 |          2 |          1 |  2.000x | crossover - 2x from 2.7% more SMs         |
|           296 |          2 |          2 |  1.000x | no gain - 296 = 2 x 148 fills 148 exactly |
|           304 |          3 |          2 |  1.500x | crossover again                           |
|          3584 |         25 |         24 |  1.042x | a real transformer MLP shape, see below   |
|         50000 |        338 |        329 |  1.027x | asymptote at the 1.027x SM ratio          |

footnote: thread blocks are also known as Cooperative Thread Array (CTA)

2.7% more SMs buys anywhere from **nothing** to **2x**, on shape alone. Below one wave the extra SMs have no work. At a crossover the narrower part pays for a nearly-empty second wave and loses by up to 2x. Once both need the same wave count they tie again, and now the *wider* part wastes more: at `C = 296` the 148-SM part packs two waves exactly while the 152-SM part idles 8 slots in its second. Only as `C` grows does the advantage settle on the SM ratio - still 1.4% off at 3584, within 0.03% by 50000 - which is why vendors quote peak on enormous matmuls, the one place the staircase is flat.

The `3584` row is a shape you actually run: the MLP up-projection of a Llama-3.1-8B forward pass at 8Ki tokens. `hidden_size=4096` and `intermediate_size=14336` give an `8192 x 14336` output, which over a `128 x 256` tile is `64 * 56` = 3584 blocks, once per layer for 32 layers. It lands *above* the 1.027x ratio - the staircase straddles the ratio rather than approaching it from below.

So **an SM count does not tell you a throughput advantage** without your shapes, and a shape tuned on one part can land on the wrong side of a crossover on another. To place yourself, count your blocks and divide by your own SM count.

A published peak is an **aggregate over the whole part**, never a per-SM rate: B300's 2250TFLOPS bf16 is what all 148 SMs deliver together, about 15.2 each. A single-wave matmul is bounded by that per-SM rate alone.

**And the count is SKU-dependent, so the published peak moves with it.** NVIDIA gives 160 SMs for "the full GPU implementation", with the caveat that "available SM count and HBM capacity varies by SKU" - the same gap the [cache table](../../compute/accelerator/README.md#caches) records a generation back, `GH100 full implementation` at 144 against `H100 SXM`'s 132. B300 enables 148 of the 160 and GB300 152, and B200, a Blackwell rather than Blackwell Ultra GPU, also has 148. Dividing each published B300 figure by 148 and scaling to 152 gives what 152 SMs would deliver at B300's clock:

| dtype | published | per SM (/148) | at 152 SMs |
| :---- | --------: | ------------: | ---------: |
| bf16  |      2250 |         15.20 |       2311 |
| fp8   |      4500 |         30.41 |       4622 |
| mxfp4 |     13500 |         91.22 |      13865 |
| nvfp4 |     13500 |         91.22 |      13865 |

Every dtype moves by that same 1.027x, yet GB300's published bf16 peak is 2500, not 2311. Worked back through the [TFLOPS formula](../../compute/accelerator/README.md#how-to-calculate-theoretical-tflops), the remaining 8.2% means a Tensor Core clock of 2008MHz against B300's 1856MHz in the [clock table](../../compute/accelerator/README.md#clock-speed); NVIDIA publishes neither clock, and GB300's 152 SMs come from its users, not from NVIDIA. So a peak can't be carried from one part to another by the SM count alone. Note the asymmetry: the SM count's 2.7% share of the gap in *published* peak is exact arithmetic, if GB300 has 152 SMs, while its share of the gap in *achievable* throughput is the staircase above - nothing, 2x, or 2.7% depending entirely on shape.

To get the SM count of your accelerator:

```bash
python -c "import torch; p=torch.cuda.get_device_properties(0); print(p.name, p.multi_processor_count)"
```

### Number and size of attention heads

Generally, it's most computationally efficient to keep the ratio of `h/a` as large as possible without accuracy degradation. A good figure from [The Case for Co-Designing Model Architectures with Hardware](https://arxiv.org/abs/2401.14489) showing this effect is:

![attention heads](images/attention-less-heads.png)


### Flash attention

If you're using [Flash Attention](https://github.com/Dao-AILab/flash-attention), good news! These MHA sizing constraints are taken care of for you. Your only constraint is to have a large enough ratio of `h/a` to saturate your GPU cores:

![flash attention](images/flash-attention.png)

Which *version* you run matters as much as whether you run it at all, because each major version targets an accelerator generation - FA3 for Hopper, FA4 for Blackwell - and an older version on newer hardware leaves the new architecture's features unused. This book measures the difference: on an 8B causal attention shape, FA4 on B200 against FA3 on H200 gives **1.88x on `forward`+`backward` at 8Ki sequence length, rising to 1.95x at 32Ki**, against a 2.28x hardware ratio - so attention is close to the ceiling and is *not* what limits that particular upgrade. See [FA3 vs FA4](../../insights/when-to-upgrade-gpus/README.md#worked-example-meta-llamallama-31-8b-training-step-fa3-vs-fa4) for the full comparison and the scripts that produce it.

The trap is the gap between silicon and kernels. A fully usable FA4 took many months to appear - it was still beta when the measurement above was taken - and until then the fallback was FA2, which is very slow on Blackwell precisely because it cannot exploit the new architecture. So a new accelerator can be sitting in the rack while its attention kernel is not ready, which makes the version you can actually run a constraint on the upgrade rather than a detail of it; [Software support: the cost of switching too early](../../insights/when-to-upgrade-gpus/README.md#software-support-the-cost-of-switching-too-early) treats this as a hard gate. HF Transformers auto-selects the backend per accelerator through `attn_implementation`, so check which version it actually chose instead of assuming the newest.

### SwiGLU-based MLP

Models such as PaLM, LLaMA, Mistral and others use the SwiGLU activation function in place of the more common GLU activation function.

The SwiGLU-based MLP contains an additional learned matrix in its activation function. There the MLP block contains 3 matrices instead of the original 2. To preserve the total number of parameters in the MLP block the paper that introduces [SwiGLU](https://arxiv.org/abs/2002.05202) proposes to use `dim_mlp = 8/3*dim_attn` instead of the typical `dim_mlp = 4*dim_attn`. The [The Case for Co-Designing Model Architectures with Hardware](https://arxiv.org/abs/2401.14489) paper provides recommendations for finding the value of hidden dimension (`h`) that would lead to the best `matmul` performance, and if you used `8/3*h` is likely to result in a much slower MLP block, because `8/3` will break all the alignments.

In order to overcome this problem one only needs to realize that the `8/3` coefficient is only a suggestion and thus it’s possible to find other near by coefficients that would lead to better-shaped MLP matrices. In fact if you look at the publicly available LLama-2 models, its 7B variant uses `11008/4096 = 2.6875` as a coefficient, which is quite close to `8/3 = 2.667`, and its 70B variant uses a much larger `28672/8192 = 3.5` coefficient. Here the 70B variant ended up with an MLP block that contains significantly more parameters than a typical transformer block that doesn’t use SwiGLU.

Now that we know the recommended coefficient isn’t exact and since a good `h` has already been chosen, one can now search for a good nearby coefficient that still leads to high-performance GEMMs in the MLP. Running a brute-force search reveals that Llama-2-7B’s intermediate size is indeed one of the best performing sizes in its range.

Here is [swiglu-maf-bench.py](benchmarks/matrix-shape/swiglu-maf-bench.py) that can be easily adapted to your use-case and once run on the target hardware the training will happen on, you will be able to find the best hidden size of the MLP.

Let's run it on H100 with `h = 4096`:

```bash
./swiglu-maf-bench.py
Wanted the closest to 10922 d_ff value that leads to the highest TFLOPS (d_hidden=4096)

Searching 50 steps in the range of 10822 .. 11022
Results: baseline, followed by near-by best performing d_ff results:

 d_ff  tflops mlp_params
-------------------------
10922  272.73 134209536
-------------------------
10944  398.38 134479872
10848  395.62 133300224
10880  395.52 133693440
10912  395.16 134086656
11008  395.01 135266304
```

As it can be easily seen the `8/3*4096=10922` leads to a rather slow performance. But `10944`, which is just `22` bigger than `10922`, gives a whooping 46% speedup for the `matmul`. The total corresponding MLP parameters is printed as well, should you want to choose slightly slower choices but with a different number of parameters.


### Final recommendations for model sizing

The full recommendations are:
1. Vocab size divisible by 64
2. Microbatch size as large as possible
3. `b*s`, `h/a`, and `h/t` should be divisible by a power of 2
4. `(b*a)/t` should be an integer
5. `t` should be small as possible
6. For SwiGLU search for the best performing hidden size close to `8/3*h`

### Additional reading

- [What Shapes Do Matrix Multiplications Like?](https://www.thonking.ai/p/what-shapes-do-matrix-multiplications)




## NUMA affinity

[Non-uniform memory access (NUMA)](https://en.wikipedia.org/wiki/Non-uniform_memory_access) is a computer memory design used in multiprocessing, where the memory access time depends on the memory location relative to the processor. As modern servers have more than one CPU to get the best performance accelerators residing in the same NUMA node as the corresponding CPU should have the processes bound to that same NUMA node.

First, let's understand what do NUMA nodes signify.

Here is a typical A100 8x GPUs server NUMA nodes diagram:

![a100 server numa nodes](images/a100-server-hwloc.png)

As you can see it has 2 CPUs, each defining a NUMA block, and each such block contains a group of 4 GPUs. The GPUs are the gray blocks that say `CoProc` with 108 compute units (SMs) and 79GiB of memory.

footnote: the diagram was generated by `lstopo a100.png` from [hwloc](https://github.com/open-mpi/hwloc).

If you're using Hyper-Threads then you want to use `lstopo -l` to see the HT core count presented correctly. For example if you have 2 NUMA nodes with 8 accelerators and 104 physical cpu-cores and 208 logical cores - thus (`208/8=26` HT-cores per GPU), then the HT cores will be for:

- gpu0..3 `[0, 1,  2, 3, ...,  51, 104, 105, 106, ..., 129]`
- gpu4..7 `[52, 53, 54, ..., 103, 156, 157, 158, ..., 207]`

You first get the physical cpu-core counts and then the remaining HT cores, hence the strange gap.

If this is an NVIDIA node, the other way to easily see the CPU affinity is to run:

```bash
$ nvidia-smi topo -m
        GPU0    GPU1    GPU2    GPU3    GPU4    GPU5    GPU6    GPU7    CPU Affinity    NUMA Affinity
GPU0     X      NV18    NV18    NV18    NV18    NV18    NV18    NV18    0-51,104-155    0
GPU1    NV18     X      NV18    NV18    NV18    NV18    NV18    NV18    0-51,104-155    0
GPU2    NV18    NV18     X      NV18    NV18    NV18    NV18    NV18    0-51,104-155    0
GPU3    NV18    NV18    NV18     X      NV18    NV18    NV18    NV18    0-51,104-155    0
GPU4    NV18    NV18    NV18    NV18     X      NV18    NV18    NV18    52-103,156-207  1
GPU5    NV18    NV18    NV18    NV18    NV18     X      NV18    NV18    52-103,156-207  1
GPU6    NV18    NV18    NV18    NV18    NV18    NV18     X      NV18    52-103,156-207  1
GPU7    NV18    NV18    NV18    NV18    NV18    NV18    NV18     X      52-103,156-207  1
```
On this 8-GPU node you can see the `CPU Affinity` column which tells you which cores reside together with the first and the second group of GPUs, and the `NUMA Affinity` column.

Now that it's clear that the various compute components are placed in 2 or more groups, to achieve the best performance we need to ensure that the components communicate within the group they belong to, and avoid any cross-talk. For example, if gpu0 belong to NUMA node 0, then the process that drives this GPU should only use cpu-cores from NUMA node 0.

The same should apply to networking or any other components that you may have control over.

Practically though in my experience so far if your workload is very light on CPU work this change will make very little difference to the overall performance, but can be quite impactful if a lot of CPU use is done. On the other hand if doing the most efficient thing is easy, even the tiniest improvement is likely to accumulate over long training jobs, so it's worth to implement, IMHO.

### What NUMA binding is worth

These measurements come from the [host allocator benchmarks](#benchmark-setup), on 2-socket nodes where each socket is one NUMA node.

#### Offloaded-optimizer training step

The step does the optimizer's work on the CPU. The table shows the median step time in ms with the 8 ranks unbound, free to run on any CPU core, or each bound to its GPU's socket; the % is how much binding cut the step time:

| Allocator           | Xeon 8488C<br>unbound | Xeon 8488C<br>bound | Xeon 8559C<br>unbound | Xeon 8559C<br>bound |
| :------------------ | --------------------: | ------------------: | --------------------: | ------------------: |
| glibc               |                  8410 |       7512 (+10.7%) |                  4941 |       4405 (+10.9%) |
| jemalloc            |                  8295 |        7508 (+9.5%) |                  4733 |        4412 (+6.8%) |
| jemalloc, decay off |                  8446 |       7521 (+10.9%) |                  4928 |       4406 (+10.6%) |
| gperftools TCMalloc |                  8400 |       7526 (+10.4%) |                  4792 |        4409 (+8.0%) |
| Google TCMalloc     |                  8202 |        7503 (+8.5%) |                  4721 |        4410 (+6.6%) |
| mimalloc            |                  8404 |       7492 (+10.9%) |                  4977 |       4398 (+11.6%) |

#### `DataLoader` placement

A `DataLoader` worker writes each batch to shared memory, and the main process maps, reads and frees it. If the two run on different sockets, the main process may read each batch from the other socket's memory. Unbound, the scheduler may spread the processes over both sockets, or move them during the run.

The table shows the medians of 6 glibc [`DataLoader` benchmark](#benchmark-setup) runs per placement: unbound; the main process and its workers on the same socket; and the main process on one socket with its workers on the other. Kernel CPU is the time the CPU spent in the kernel on behalf of those processes during loading, warmup included. The % shows how much better (+) or worse (-) each placement did than unbound:

| Metric                          | CPU        | unbound |   same socket |  other socket |
| :------------------------------ | :--------- | ------: | ------------: | ------------: |
| images/sec                      | Xeon 8488C |     579 |   567 (-2.0%) |   557 (-3.7%) |
|                                 | Xeon 8559C |     578 |   580 (+0.3%) |   575 (-0.6%) |
| main process's kernel CPU, secs | Xeon 8488C |    21.7 | 17.0 (+21.5%) |  23.5 (-8.6%) |
|                                 | Xeon 8559C |    20.3 | 13.3 (+34.6%) |  20.0 (+1.7%) |
| workers' kernel CPU, secs       | Xeon 8488C |    60.4 |  59.7 (+1.2%) |  63.3 (-4.8%) |
|                                 | Xeon 8559C |    63.0 |  60.9 (+3.4%) |  63.9 (-1.5%) |

- Workers on the other socket gave the lowest images/sec on both CPU types.
- Binding to one socket cut the main process's kernel CPU by a fifth to a third, but didn't help images/sec: on the Xeon 8488C it cost about 2%.

Binding pays off in the training step above. Bind each rank at launch, so its `DataLoader` workers inherit the binding and stay on its socket: see [NUMA process binding](#numa-process-binding).

### NUMA process binding

There are multiple ways to accomplish the binding of processes to the cpu-cores of the right NUMA node.

#### numactl

One of the most common tools to do that is using `numactl`, which sets the NUMA affinity as it launches a new process.

For example, let's see how it can be integrated with the `torchrun` launcher.

This launcher currently needs a helper util [numa-set.sh](benchmarks/numa/numa-set.sh) to perform NUMA affinity settings, once you downloaded it and made it executable, you can now get the right NUMA affinity using:

```bash
torchrun --nproc_per_node=8 --role : --tee 3 --no-python ./numa-set.sh your-program.py
```

Note: you'd need `numactl` installed on your system for this util to work.

For example, here is how you can validate that the assignments are correct:
```bash
torchrun --nproc_per_node=8 --role : --tee 3 --no-python ./numa-set.sh python -c \
'import os; cores=os.sched_getaffinity(0); print(f"{len(cores)} visible cpu cores: {cores}")'
```

On a system with 208 HT cpu-cores, you will most likely see:

```
[:0]:104 visible cpu cores: {0, 1, 2, 3, 4, 5...
[:1]:104 visible cpu cores: {0, 1, 2, 3, 4, 5...
[:2]:104 visible cpu cores: {0, 1, 2, 3, 4, 5...
[:3]:104 visible cpu cores: {0, 1, 2, 3, 4, 5...
[:4]:104 visible cpu cores: {52, 53, 54, 55, ...
[:5]:104 visible cpu cores: {52, 53, 54, 55, ...
[:6]:104 visible cpu cores: {52, 53, 54, 55, ...
[:7]:104 visible cpu cores: {52, 53, 54, 55, ...
```

The first 4 accelerators use the first half of the cpu-cores and the other 4 the second half, which matches the earlier explanations of the right setting.

If you remove `./numa-set.sh`, you'd get:

```bash
torchrun --nproc_per_node=8 --role : --tee 3 --no-python python -c \
'import os; cores=os.sched_getaffinity(0); print(f"{len(cores)} visible cpu cores: {cores}")'
```
You will see that all 8 processes see all 208 cpu-cores:
```
[:0]:208 visible cpu cores: {0, 1, 2, 3, ...
```

so as each process has access to any cpu-core - a cross talk may occur, which may introduce a small performance overhead.


#### os.sched_setaffinity

You can, of course, change the NUMA affinity after the program was launched. You saw the use of `os.sched_getaffinity` to get the current settings, and the corresponding `os.sched_setaffinity` is used to change it.

```python
import os
os.sched_setaffinity(0, [0, 1])
```
Here we told the system that the process running this script (`0`) can only use cpu-cores `0` and `1`.

So now we just need to figure out how to programmatically get the right cpu sets for each accelerator's process. Here is how to do it with [pynvml](#pynvml).

#### pynvml

If you're using NVIDIA GPUs, `pynvml` (`pip install nvidia-ml-py` - the module is still imported as `pynvml`) can be very helpful to get all sorts of information about the GPU and not needing to call `nvidia-smi` - in this situation we are going to use it to tell us the correct CPU affinity given a GPU index.

In [numa-set-pynvml.py](benchmarks/numa/numa-set-pynvml.py) you will find a working helper function that you could call at the very top of your training loop like so:
```python
import os
gpu_index = int(os.environ.get("LOCAL_RANK", 0))
set_numa_affinity(gpu_index, verbose=True)
```
call it before `DataLoader` is initialized to get the workers use the right cpu-cores!

Normally, the local process rank equals the GPU index, but if one uses `CUDA_VISIBLE_DEVICES` - this might not be true any longer - if you use it, you will need to remap the process rank to the actual index:

```python
gpu_index = int(os.environ.get("LOCAL_RANK", 0))
if "CUDA_VISIBLE_DEVICES" in os.environ:
    ids = list(map(int, os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")))
    gpu_index = ids[gpu_index] # remap
```

The other gotcha can be `CUDA_DEVICE_ORDER` which typically defaults to `PCI_BUS_ID`, but one could also set it to `CUDA_DEVICE_ORDER=FASTEST_FIRST` if you have mixed GPUs, but it's very very unlikely that you will run into this in a high end server setup, so you can safely ignore this.


#### srun

If using SLURM and you're OK with using `srun` as the launcher, rather than `torchrun`, `accelerate`, etc., it'll do all the binding work for you automatically. See the full launcher [here](../../orchestration/slurm/launchers/srun-launcher.slurm).

To make it NUMA affinity-ready all you need to add is these 2 headers:
```
#SBATCH --gres-flags=enforce-binding
#SBATCH --ntasks-per-socket=4
```

`--ntasks-per-socket=4` assumes you have 2 cpu sockets with 8 accelerators - so `8/2=4` accelerators per socket.

This is an even more precise solution, since it'd assign each process its own group of cpu-cores, rather than just give all the NUMA node 0 cpu-cores to the processes driving accelerators 0-3, and NUMA node 1 cpu-cores to the processes driving accelerators 4-7.

#### Specific launchers

Various launchers have support for NUMA affinity settings:

- [HF Accelerate](https://github.com/huggingface/accelerate) has a flag `--enable_cpu_affinity` that you add to the `accelerate` launch command and it'll do this for you. Available since `accelerate>0.28.0`.
- [torchrun](https://github.com/pytorch/pytorch) doesn't have it, but I showed how to do it in this [section](#numactl).
- srun was covered [here](#srun).


## DataLoader

### Asynchronous DataLoader

The default setting is `num_workers=0`, which means whenever you call `next(iter(dataloader))` the data is actively fetched in real time - which means there will be an IO overhead and if there are any transforms those would be applied in real time as well - all blocking the accelerator's compute.

The solution is to use the asynchronous `DataLoader` by setting `num_workers > 0`. Typically, unless your `DataLoader` is extremely slow 2 workers is enough:

```
DataLoader(..., num_workers=2, ...
```

Now when `next(iter(dataloader))` is called the data should be already in the CPU memory with all the transforms done. It still needs to be copied to the accelerator memory - to speed that up see [Pinned memory and non blocking device copy](#pinned-memory-and-non-blocking-device-copy).

Here is a benchmark which emulates a slow data transform: [num-workers-bench.py](benchmarks/dataloader/num-workers-bench.py)

```
num_workers=0: average time: 5.388
num_workers=1: average time: 3.900
num_workers=2: average time: 1.333
num_workers=3: average time: 0.839
num_workers=4: average time: 0.875
```

So you can see that in this particular case the speed was dramatically improving up to 3 workers. If the `DataLoader` is very light and does very little the difference will be much smaller, but 0 workers will always lead to the biggest overhead.

By measuring the performance of your workload you can finetune this number by trying lower and higher values. But remember that each one of the workers may consume a lot of CPU memory. So on a node of 8 accelerators with 2 workers, that would be 16 additional processes. Nowadays, the compute nodes have often hundreds of cpu cores and TBs of CPU memory so there should be plenty of resources for many workers to be supported. In the past it was a different story.

Also note that because any data transforms are applied asynchronously and ahead of time, the CPU and memory speed don't matter much in this case. e.g. with 2 workers as long as the next iteration data preparation takes less than 2 compute iterations the `DataLoader` shouldn't be a bottleneck.

Beware that sometimes you may encounter problems using `num_workers > 0` - the pytorch Issues has a few related Issues that haven't been resolved in several years, where a worker would hang. In particular when having 2 `Dataloader`s. In fact we had this problem during BLOOM-176B training, where the training `Dataloader` worked fine with 2 workers, but once eval `Dataloader` was added it'd randomly hang - so we after failing to figure it out we resorted to a workaround of `num_workers=0` just for the eval and switch to doing it very rarely. Eventually, we stopped doing eval altogether and started doing lm-harness style async eval done to the saved intermediary checkpoints instead, which also sped up the training process.

case study: during IDEFICS-80B training we were using a streaming `Dataloader` which worked really bad and it was consuming huge amounts of memory per worker, and it'd spike often, and we had about 1TiB of CPU memory and we couldn't spawn enough workers - so the `Dataloader` was a bottleneck. We didn't have time to find a better solution at that time so we finished training with it.



### Pinned memory and non-blocking device copy

A combination of:

1. `DataLoader(pin_memory=True, ...)`
2. `batch.to(device="cuda", non_blocking=True)`

is likely to make the `DataLoader` less of a bottleneck.

1. Enabling pinned memory allows for a more efficient data transfer from CPU to accelerator memory.
2. non-blocking will further speed things up by allowing some overlap between compute and data movements

Here is a small benchmark demonstrating the difference: [pin-memory-non-block-bench.py](benchmarks/dataloader/pin-memory-non-block-bench.py). When I run it on an A100 80GB-PCIe, the output was:
```
pin_memory= True, non_blocking= True: average time: 0.459
pin_memory= True, non_blocking=False: average time: 0.522
pin_memory=False, non_blocking= True: average time: 0.658
pin_memory=False, non_blocking=False: average time: 0.646
```
so you can see that `pin_memory=True`+`non_blocking=True` is a worthy change.

For more background you can read [1](https://docs.pytorch.org/docs/stable/notes/cuda.html#use-pinned-memory-buffers) and [2](https://developer.nvidia.com/blog/how-optimize-data-transfers-cuda-cc/).

Notes:
- Pinned memory is treated specially by the OS, by preventing the paging out when the total available memory is low, so it reduces the total amount of available memory to other programs. Thus use with care.
- I recall that a few times people reported problems when using pinned memory - I think it's mostly when the system doesn't have much CPU memory to start with or they used too much of pinned memory, so the OS can start swapping heavily.
- If you measure your [per iteration TFLOPS](#tflops-as-a-performance-metric) you can compare the throughput with and w/o these changes and choose the one that works the best. It'd be even easier to see the impact if you measure the `DataLoader` overhead separately from the `forward/backwards` and post-compute (usually logging, which can be surprisingly slow at times).


## torch.compile

`torch.compile` speeds up both training and inference by tracing your model into a graph and generating fused kernels for it. It shipped in PyTorch 2.0 and as of 2026-08 much of the ecosystem runs it by default, but getting a good speedup on an arbitrary model is still not automatic - the tracer has to be able to see your code, and that is where the work is.

### Where it pays off

Look back at the three groups in [Anatomy of Model's Operations](#anatomy-of-models-operations), because they behave very differently under compilation:

1. **Tensor contractions** already dispatch to vendor GEMM libraries running near the hardware limit, so there is little here for a compiler to win. `mode="max-autotune"` will search Triton matmul variants and can occasionally beat the vendor library, but this is the least promising group.

2. **Statistical normalizations** and 3. **element-wise operators** are where the wins are. These are memory-bandwidth-bound rather than compute-bound: each reads its input from HBM, does very little arithmetic, and writes the result back. Eager mode pays that round-trip once per operation. Fusing a chain of them into a single kernel pays it once for the whole chain. That is the bulk of what `torch.compile` does to a transformer, and it is why a model made of many small operations gains more than one dominated by large matmuls.

So the speedup to expect is a function of how much of your step time sits in group 2 and 3 work. Profile first with the [PyTorch performance profilers](../../debug/pytorch.md#profilers), then compile.

A separate win applies when you are launch-bound rather than bandwidth-bound: `mode="reduce-overhead"` captures the step into CUDA graphs and replays one launch sequence instead of issuing thousands of individual kernel launches. This matters most at small batch sizes and in low-latency inference decode, where the accelerator sits idle waiting for the CPU to feed it. It costs memory, since the captured graph pins its buffers, and it needs static shapes.

Two measurements on a single NVIDIA B200 with `torch=2.13.0+cu130` and `transformers=5.14.1`, taken 2026-12-03, bracket the range; in both, the `forward` row is inference under `no_grad` while the two backward rows enable gradient checkpointing, which is standard practice at this size and is what keeps the 8B step within one GPU's memory. The first is a small model at a short sequence - Llama 3.2 1B (`NousResearch/Llama-3.2-1B`), bf16, SDPA, batch 1 x sequence 512 - where each step is a handful of milliseconds and is therefore dominated by kernel-launch overhead and the memory-bandwidth-bound work of groups 2 and 3. This is `torch.compile` at its most flattering. Steady-state step time after warmup, ratio against eager in parentheses:

| workload         | eager  | `torch.compile()` | `mode="reduce-overhead"` | `mode="max-autotune"` |
| :--------------- | -----: | ----------------: | -----------------------: | --------------------: |
| forward (infer)  |  8.0ms |      2.4ms (3.3x) |             1.7ms (4.6x) |          1.9ms (4.2x) |
| forward+backward | 48.4ms |     12.5ms (3.9x) |             7.6ms (6.4x) |          7.6ms (6.4x) |
| + AdamW step     | 54.4ms |     18.3ms (3.0x) |            17.1ms (3.2x) |         17.1ms (3.2x) |

The second is a large model at a long sequence - Llama 3.1 8B (`meta-llama/Llama-3.1-8B`), same dtype and attention backend, batch 1 x sequence 32Ki - where each step takes seconds, nearly all of it in large matmuls (group 1) that already run near the hardware limit on the vendor GEMM library, and in attention, which runs the same flash kernel whether compiled or not:

| workload         | eager    | `torch.compile()` | `mode="reduce-overhead"` | `mode="max-autotune"` |
| :--------------- | -------: | ----------------: | -----------------------: | --------------------: |
| forward (infer)  |  755.8ms |   598.5ms (1.26x) |          598.8ms (1.26x) |       599.3ms (1.26x) |
| forward+backward | 3096.8ms |  2533.3ms (1.22x) |         2536.0ms (1.22x) |      2531.3ms (1.22x) |
| + AdamW step     | 3087.8ms |  2529.1ms (1.22x) |         2530.6ms (1.22x) |      2532.9ms (1.22x) |

The `+ AdamW step` row is no slower than `forward+backward`, although the optimizer step itself takes about 68ms. This B200 runs the step at its power cap, and on the weights AdamW has updated it holds a 3-4% higher clock - 1527MHz against 1473MHz - than on the pretrained weights the other two rows compute on, which saves more than the optimizer step costs. Each row's eager and compiled cells compute on the same weights, so the ratios hold.

The gap between the two tables is the whole lesson. The small overhead-bound model gains up to about 6x; the large compute-bound one about 1.2x. Two effects stack on the 1B model. First, its plain step is launch- and bandwidth-bound, so fusing the many small kernels is a large win by itself. Second, the two backward rows enable gradient checkpointing, which discards activations and recomputes the whole forward during the backward - so each of those steps runs the forward twice. On a tiny model that extra forward is itself launch-bound, and compile fuses the recomputed kernels just as cheaply as the originals, absorbing most of it - which is why the `forward+backward` and `+ AdamW` rows show a larger speedup than the `forward`-only row.

On the 8B step neither effect is large: the GEMMs already run at cuBLAS peak, the checkpointing recompute is more of those same matmuls, and the launch gaps compile would close are a rounding error against kernels that run for milliseconds. What is left for compile is the fusion of groups 2 and 3 - the RMSNorms, the rotary embeddings, the MLP's SiLU and multiply, the residual adds - and that is the 1.22-1.26x. The same step at 8Ki tokens gains 1.27-1.36x, because attention, which compile leaves to the same flash kernel, grows with the square of the sequence: it is about 13% of the forward's FLOPs at 8Ki tokens and about 36% at 32Ki, so the share compile can work on shrinks as the sequence grows. All three compiled modes land on the same speedup - `max-autotune`'s Triton matmul search cannot beat cuBLAS on these shapes, and `reduce-overhead`'s CUDA graphs remove a launch overhead that is already negligible. So the speedup to expect tracks how bandwidth- or launch-bound your step is, which is exactly what the profiling in [Where it pays off](#where-it-pays-off) is meant to tell you: a model of many small operations, or any model run at a small batch and short sequence, gains the most, while a dense-matmul workload at a long sequence gains the least.

The cold-start cost is real and, when the steady-state gain is small, is what decides whether compiling is worth it at all. With a fresh Inductor cache the first `forward+backward` step took about 20s (1B) and 44s (8B) under default compile, rising to 83s (1B) and 200s (8B) under `max-autotune`. On the 1B model default compile saves ~36ms per step, so it breaks even against eager in roughly 550 steps. On the 8B it saves ~560ms per step and breaks even in about 70 steps, while `max-autotune` needs about 350 steps to buy back its longer compile and then runs no faster than the default - and for a ten-step smoke test either one is pure cost. The `+ AdamW step` rows' cold column is only a few seconds because the benchmark resets the compiler after each cell, and the recompile finds the `forward+backward` cells' kernels in Inductor's disk cache. Compilation also improves between PyTorch releases, so treat the absolute milliseconds as dated to this toolchain rather than as a permanent property of the models.

If you want to experiment yourself, both tables come from [torch-compile-bench.py](benchmarks/torch-compile-bench.py): a single loop over the workloads and modes that builds a fresh model per cell, enables gradient checkpointing on the backward workloads (which also keeps the 8B/32Ki step within one GPU's memory), resets the compiler after each cell, since the CUDA graphs of `reduce-overhead` and `max-autotune` keep their memory pools until their compiled code is dropped, times the first step as the cold-start cost and the mean of the following steps as the steady state, and prints one row per mode with the ratio against eager. Model, sequence length, batch, seed, and the mode list are variables at the top of the file (`SEED = 42`); the 8B figures above are the defaults, and the 1B table comes from uncommenting the two `NousResearch/Llama-3.2-1B` / `SEQ = 512` lines (batch stays 1). The seed pins the random input tokens so re-runs see the same data. It runs SDPA under its own name, `sdpa_causal`, because under transformers' `sdpa` a compiled model gets a materialized causal mask - in eager it gets none - and SDPA can't run its flash kernel with a mask: with it, every compiled mode of the 8B ran at 0.93-0.98x of eager, which an earlier version of this section reported. Under `sdpa_causal` SDPA gets no mask and `is_causal=True`, compiled or not, which is exact for inputs without padding, as here.

### What makes it hard

The tracer has to turn your `forward` into a graph, and anything it cannot trace becomes a **graph break** - it compiles what it can, falls back to eager for the untraceable part, then starts a new graph. Every break is also a fusion boundary, so a model with many breaks can "work" under `torch.compile` and gain almost nothing. Data-dependent control flow, `.item()`, `print` and unsupported operations all break the graph.

The other trap is **recompilation**. A compiled graph is specialized to the shapes it was traced on, so a new sequence length triggers a recompile, and that only happens a bounded number of times (`torch._dynamo.config.recompile_limit`, 8 by default) before the compiler gives up on that function and runs it eager from then on. Variable-length batches are the usual cause, and they are common - so if your inputs vary in shape, `torch.compile(model, dynamic=True)` is the normal answer. It compiles one shape-agnostic graph up front, giving up some peak performance in exchange for never recompiling. Reach for it as the default when shapes vary, rather than as a fix after you notice the recompiles.

Neither trap is mysterious - both are printable:

```bash
TORCH_LOGS="graph_breaks,recompiles" python train.py
```

which reports each break against the line of your code that caused it, and each recompile against the guard that failed. `torch.compile(model, fullgraph=True)` promotes breaks to errors, which is the quickest way to find all of them at once.

Compilation itself costs wall-clock time on the first step, and again after any change that invalidates the cache. When the model is one block repeated `n` times, compiling the block instead of the whole model cuts that cost sharply, because the compiler does the work once and reuses it for every layer.

If you tried it and things don't work you:
1. may report it to the PyTorch team, ideally with a small reproducible example
2. can work through PyTorch's own [torch.compile troubleshooting guide](https://docs.pytorch.org/docs/stable/user_guide/torch_compiler/torch.compiler_troubleshooting.html), which is maintained alongside the compiler and has sections for each of the failure modes above, and you might be able to make some things work, and may still need to report some issues to PyTorch

Use a recent PyTorch release - the compiler improves substantially between versions, and a problem you hit on an older one may not exist on the current stable.


<a id="automatic-garbage-collection"></a>
## Automatic vs. synchronized garbage collection

Python periodically performs an [automatic garbage collection](https://docs.python.org/3/library/gc.html) based on internal heuristics. The problem with automatic garbage collection is that different ranks may perform it at different times. A full garbage collection, which walks every object the garbage collector tracks, stops its rank, and since groups of ranks exchange parameters and gradients in lockstep, all the others in the same collective group wait for it to finish before they can move on with their runs. A few steps later another rank collects, and they all wait again. Usually one can see this by studying [the MFU plot](#mfu-vs-hfu) where downward spikes can be observed. Collecting on every rank at the same step makes all of them pause at once, which is much more efficient.

There are two kinds of garbage collection:

1. **Quick:** checks only the recently created objects, as most objects are needed only briefly. An object that is still in use after a few such checks is considered long-lived, and quick garbage collections no longer check it.
2. **Full:** checks all the objects, including the long-lived ones. With millions of objects this can take hundreds of milliseconds, so Python runs it much less often.

Automatic garbage collection uses both, and Python decides when to run each. `gc.disable()` turns off both. `gc.collect()` always runs a full one, right when it's called.

[gc-straggler-bench.py](benchmarks/gc/gc-straggler-bench.py) trains a Llama-3.1-8B-shaped model with [FSDP2 (ZeRO-3 mode)](../model-parallelism/README.md#parallelism-network-collectives), full [activation checkpointing](#gradient-checkpointing) and 32Ki tokens per GPU, under Python 3.12. Each rank also holds 2 million long-lived Python records, and in every step makes garbage with reference cycles, also called circular references: objects that point at themselves or each other, which reference counting alone can't free. The last rank makes twice as much of it as rank 0, so that automatic garbage collections come at different steps on different ranks. The settings compared:

1. **Automatic:** Python decides when to collect.
2. **Every 50 steps** or **every step:** `gc.disable()` before the first step, then `gc.collect()` on every rank at the same step.
3. **With freeze:** the same, plus `gc.freeze()`, called once before the first step. It tells the garbage collector that everything created until then, such as the model, the tokenizer or a dataset index, is not to be considered for removal. These objects stay in use for the whole run, so checking them again in every full garbage collection only wastes time.

Mean step time in ms, each step timed on its slowest rank. In all the tables here the % is against automatic garbage collection, + is better:

| GPU  | Ranks | Automatic | Every 50 steps | Every step    | Every 50 steps,<br>with freeze | Every step,<br>with freeze |
| :--- | ----: | --------: | -------------: | ------------: | -----------------------------: | -------------------------: |
| B300 |     8 |      3265 |   2989 (+8.4%) |  3028 (+7.3%) |                   2974 (+8.9%) |               2964 (+9.2%) |
| B300 |    16 |      3425 |  2951 (+13.8%) | 3011 (+12.1%) |                  2938 (+14.2%) |              2927 (+14.5%) |
| B300 |    32 |      3711 |  2986 (+19.5%) | 3064 (+17.4%) |                  2972 (+19.9%) |              2961 (+20.2%) |
| H200 |     8 |      6341 |   6043 (+4.7%) |  6026 (+5.0%) |                   6027 (+4.9%) |               6025 (+5.0%) |
| H200 |    16 |      6450 |   5977 (+7.3%) |  5958 (+7.6%) |                   5958 (+7.6%) |               5957 (+7.6%) |
| H200 |    32 |      6819 |  6094 (+10.6%) | 6083 (+10.8%) |                  6083 (+10.8%) |              6078 (+10.9%) |

- **Automatic here works out to a full garbage collection every 27 steps on rank 0, and every 14 on the last rank,** which makes twice the garbage.
- **The ranks collect at different steps, and each time all the others wait,** which adds about 0.8s to the step. At 32 ranks, each rank ran a full garbage collection in only 11-21 of the 300 steps measured, but about 260 of them had at least one rank garbage collecting. That's why automatic garbage collection costs more with more ranks.
- **The % is smaller on H200 only because its steps take about twice as long.** The garbage collector runs on the CPU and its pause is about as long on both, so the time saved is the same: e.g. about 740ms per step at 32 ranks with freeze.
- **Collecting every step costs little to nothing if overlapped with compute.** Despite each garbage collection taking about 620ms when not using `gc.freeze()`, it adds nothing to the step on H200 and only 60-100ms on B300, because it's placed right after the optimizer step, where it overlaps the GPU work still queued.
- **With `gc.freeze()` collecting every step costs nothing,** on both H200 and B300, as it reduces each garbage collection from 620ms to 60-80ms.

Does the speed improvement come at the cost of using more memory? The less frequently the garbage is collected, the longer it stays in CPU and GPU memory. Here is the peak CPU memory per rank in GiB, the median over the ranks, without freeze, which made no difference here:

| GPU  | Ranks | Automatic | Every 50 steps | Every step   |
| :--- | ----: | --------: | -------------: | -----------: |
| B300 |     8 |      3.35 |   3.61 (-7.9%) | 3.19 (+4.7%) |
| B300 |    16 |      3.42 |   3.68 (-7.7%) | 3.26 (+4.6%) |
| B300 |    32 |      3.42 |   3.68 (-7.8%) | 3.26 (+4.5%) |
| H200 |     8 |      2.76 |   3.02 (-9.7%) | 2.60 (+5.6%) |
| H200 |    16 |      2.98 |   3.25 (-9.0%) | 2.84 (+4.9%) |
| H200 |    32 |      3.14 |   3.41 (-8.5%) | 3.00 (+4.6%) |

So collecting every step is not only faster than automatic garbage collection, but also uses less CPU memory. Each record in this benchmark is in use for 4 steps, so by the time it becomes garbage it's already considered long-lived, and only a full garbage collection frees it. Until then the garbage piles up in memory:

- **Automatic:** for 14-27 steps, depending on the rank, as that's how often Python ran a full garbage collection.
- **Every step:** it doesn't, as it's freed in every step.
- **Every 50 steps:** for 50 steps, which is why this setting uses the most memory.

In this particular workload GPU memory was not affected by when the garbage collection runs. A training step creates many GPU tensors, but Python frees each one as soon as nothing refers to it, without waiting for the garbage collector. So the peak GPU memory was the same in every setting.

But let's say your workload creates GPU tensors that are in a reference cycle, for example a step's output stored in an object that also points at itself: such a tensor stays in GPU memory until a garbage collection finds that cycle. To see what this costs, the benchmark was run again on B300 with `--tensor-in-ref-cycle`, which in every step puts that step's output, a 256MiB tensor, into a reference cycle. Like the records, it's in use for 4 steps and then becomes garbage. Peak GPU memory allocated by PyTorch in GiB, on the rank that used the most, the same with and without freeze:

| Ranks | No tensors in<br>reference cycles | Automatic | Every 50 steps | Every step    |
| ----: | --------------------------------: | --------: | -------------: | ------------: |
|     8 |                              29.1 |      36.6 |  42.4 (-15.7%) | 30.1 (+17.8%) |
|    16 |                              23.8 |      31.3 |  37.1 (-18.4%) | 24.8 (+20.8%) |
|    32 |                              21.2 |      28.7 |  34.4 (-20.1%) | 22.2 (+22.7%) |

The tensors in reference cycles add the same amount at any number of ranks:

- **Automatic:** 7.5GiB, or 30 tensors: 4 in use and 26 that are garbage.
- **Every 50 steps:** 13.25GiB, or 53 tensors: 4 in use and 49 that are garbage.
- **Every step:** 1GiB, the 4 tensors in use and no garbage.

Therefore, the speed improvement from doing manual garbage collection on every step, with freeze, doesn't come at the cost of using more memory. If anything, it uses less.

To conclude, measure your particular workload, and if you decide to collect every step, with freeze, do:

```python
import gc
# once, before the first step
gc.collect()
gc.freeze()  # don't consider anything created until now for removal
gc.disable()
...
# in the training loop, on every rank, after opt.zero_grad() and before
# loss.item(), so that the garbage collection can overlap the queued
# GPU work
gc.collect()
```


## Memory profiler tools

In this chapter we discussed the theoretical math of how much this or that feature should consume in MBs of memory. But often in reality things aren't exactly the same. So you plan for a certain model size and batch sizes but when you come to use it suddenly there is not enough memory. So you need to work with your actual code and model and see which part takes how much memory and where things got either miscalculated or some additional missed overhead hasn't been accounted for.

You'd want to use some sort of memory profiler for that purpose. There are various memory profilers out there.

One useful tool that I developed for quick and easy profiling of each line or block of code is [IPyExperiments](https://github.com/stas00/ipyexperiments). You just need to load your code into a jupyter notebook and it'll automatically tell you how much CPU/GPU memory each block allocates/frees. So e.g. if you want to see how much memory loading a model took, and then how much extra memory a single inference step took - including peak memory reporting.

