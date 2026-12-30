# Accelerators

Compute accelerators are the workhorses of the ML training. At the beginning there were just GPUs. But now there are also TPUs, FPGAs, HPUs, QPUs, RDUs and more are being invented.

There exist two main ML workloads - training and inference. There is also the finetuning workload which is usually the same as training, unless a much lighter [LORA-style](https://arxiv.org/abs/2106.09685) finetuning is performed. The latter requires significantly fewer resources and time than normal finetuning.

In language models during inference the generation is performed in a sequence - one token at a time. So it has to repeat the same `forward` call thousands of times one smallish `matmul` (matrix multiplication or GEMM) at a time. And this can be done on either an accelerator, like GPU, or some of the most recent CPUs, that can handle inference quite efficiently.

During training the whole sequence length is processed in one huge `matmul` operation. So if the sequence length is 4Ki long, the training of the same model will require a compute unit that can handle 4Ki times more operations than inference and do it fast. Accelerators excel at this task. In fact the larger the matrices they have to multiply, the more efficient the compute.

The other computational difference is that while both training and inference have to perform the same total amount of `matmul`s in the `forward` pass, in the `backward` pass, which is only done for training, an additional 2x times of `matmul`s is done to calculate the gradients with regards to inputs and weights. And an additional `forward` is performed if activations recomputation is used. Therefore the training process requires at 3-4x more `matmul`s than inference.

## Subsections

General:
- [Benchmarks](benchmarks)

NVIDIA:
- [Troubleshooting NVIDIA GPUs](nvidia/debug.md)

AMD:
- [Troubleshooting AMD GPUs](amd/debug.md)
- [AMD GPUs Performance](amd/performance.md)

## Bird's eye view on the high end accelerator reality

While this might be changing in the future, unlike the consumer GPU market, as of 2026-12 there aren't that many high end accelerators, and if you rent on the cloud, most providers will have more or less the same few accelerators to offer.

GPUs:
- As of today, ML clouds/HPCs already have B200s/B300s, and GB200/GB300 NVL72 racks are shipping. Rubin is generally available on AWS, Google Cloud and Oracle Cloud.
- AMD's MI325X is now widely available on Tier 2 cloud providers. MI355X is starting to emerge. The first Helios racks, AMD's rack-scale MI450-series system, run workloads for Anthropic, Meta, Microsoft, OpenAI and Oracle, with no general availability yet. New: large CSPs started to offer AMD GPUs
- Intel's GPU D-series (D270, code-named Crescent Island) is an inference-oriented Xe3P data-center GPU, launched at OCP 2026 with customer sampling in H2-2026. Intel has published only its FP8 peak (1.3 PFLOPS). See [Intel GPU D-series](#intel-gpu-d-series-crescent-island)

HPU:
- Intel's Gaudi2 and Gaudi3 are available at Intel's cloud.
- Falcon Shores is to replace Gaudi in 2025 - update - the project has been canceled

TPU:
- Google's TPUs can be rented on GCP, and Google now also lets customers deploy them in their own data centers. [TorchTPU](#google-tpu) runs PyTorch on them natively, but many (most?) developers remain in the GPU land, since they don't want to be locked into a hardware which is a Google monopoly.
- Amazon's Trainium2, very similar to the TPU architecture, and Trainium3 are available only from AWS

On Pods and racks:
- Cerebras' WaferScale Engine (WSE)
- SambaNova's SambaRack (SN40L today, SN50 orderable through Supermicro since 2026-11)
- dozens of different pod and rack configs that compose the aforementioned GPUs with super-fast interconnects.

That's about it as of 2026-12-23.

The rest of this document will compare most of the above in details and if you want to read the specs please head [here](#high-end-accelerators-for-ml-workloads).

As most of us rent the compute, and we never see what it looks like, here is how an 8xH100 node looks like physically (this is the GPU tray of the Dell PowerEdge XE9680 Rack Server):

![nvidia-a100-spec](images/8x-H100-node-Dell-PowerEdge-XE9680.png)


## Glossary

- BLAS: Basic Linear Algebra Subprograms
- CPU: Central Processing Unit
- CTS: Custom Thermal Solution - a vendor-supported cooling option that allows a higher power limit than the default
- CU: Compute Unit - AMD's counterpart to NVIDIA's SM
- CUDA: Compute Unified Device Architecture - NVIDIA's GPU programming platform
- DCORE: the die core Intel reports Gaudi3 cache against; a Gaudi3 has 4 of them
- DGX: NVIDIA's turn-key accelerator server line
- ECC: Error Correcting Code
- FMA: Fused Multiply Add
- FPGA: Field Programmable Gate Arrays
- GA: Generally Available - the product can actually be bought or rented, as opposed to announced, sampling, or spec'd only
- GCD: Graphics Compute Die
- GEMM: General Matrix Multiply
- GPU: Graphics Processing Unit
- HBM: High Bandwidth Memory
- HFU: Hardware FLOPS Utilization
- HGX: NVIDIA's accelerator baseboard that OEMs build their own servers around
- HPC: High-performance Computing
- HPU: Habana Gaudi AI Processor Unit
- LLC: Last Level Cache
- MAMF: Maximum Achievable Matmul FLOPS
- MFU: Model FLOPS Utilization
- MIG: Multi-Instance GPU - NVIDIA's partitioning of one GPU into isolated instances
- MME: Matrix Multiplication Engine
- MSMF: Maximum Sustainable Matmul FLOPS
- NVL72: an NVLink domain of 72 accelerators; likewise NVL8 and NVL36
- OAM: OCP Accelerator Module - the Open Compute Project's accelerator form factor
- PSU: Power Supply Unit
- PTX: Parallel Thread Execution - NVIDIA's intermediate GPU instruction set
- QPU: Quantum Processing Unit
- RDU: Reconfigurable Dataflow Unit
- SM: Streaming Multiprocessor - NVIDIA's counterpart to AMD's CU
- SRAM: Static Random Access Memory
- TBP: Typical Board Power or Total Board Power, depending on vendor
- TDP: Thermal Design Power or Thermal Design Parameter
- TGP: Total Graphics Power
- TPC: Tensor Processing Core
- TPU: Tensor Processing Unit
- WSE: Wafer Scale Engine - Cerebras' whole-wafer accelerator
- XCD: Accelerator Complex Die - AMD's per-die cache reporting scope
- XLA: Accelerated Linear Algebra - the compiler behind PyTorch/JAX on TPUs and Trainium

[Additional glossary @ Modal](https://modal.com/gpu-glossary)

## The most important thing to understand

I will make the following statement multiple times in this book: it's not enough to buy/rent the most expensive accelerators and expect a high return on investment (ROI).

The two metrics for a high ROI for ML training are:
1. the speed at which the training will finish, because if the training takes 2-3x longer than planned, your model could become irrelevant before it was released - time is everything in the current super-competitive ML market.
2. the total $$ spent to train the model, because if the training takes 2-3x longer than planned, you will end up spending 2-3x times more.

If the rest of the purchased/rented hardware isn't chosen carefully to match the required workload, chances are very high that the accelerators will idle a lot and both time and $$ will be lost. The most critical component is [network](../../network), then [storage](../../storage/), and the least critical ones are [CPU](../cpu) and [CPU memory](../cpu-memory) (at least for a typical training workload where any CPU limitations are compensated with multiple `DataLoader` workers).

If the compute is rented one usually doesn't have the freedom to choose - the hardware is either set in stone or some components might be replaceable but with not too many choices. Thus there are times when the chosen cloud provider doesn't provide a sufficiently well matched hardware, in which case it's best to seek out a different provider.

If you purchase your servers then I recommend to perform a very indepth [due diligence before buying](../../insights/rent-or-buy-gpus/README.md#large-scale-8-gpu-servers-and-up).

Besides hardware, you, of course, need software that can efficiently deploy the hardware.

We will discuss both the hardware and the software aspects in various chapters of this book. You may want to start [here](../../training/performance) and [here](../../training/model-parallelism).



## What Accelerator characteristics do we care for

Let's use the NVIDIA A100 spec as a reference point in the following sections.

![nvidia-a100-spec](images/nvidia-a100-spec.png)

[source](https://www.nvidia.com/en-us/data-center/a100/)

### TFLOPS

Most of the work that ML training and inference do is matrix multiplication. If you remember your algebra matrix multiplication is made of many multiplications followed by summation. Each of these computations can be counted and define how many of these operations can be performed by the chip in a single seconds.

This is one of the key characteristics that the accelerators are judged by. The term TFLOPS defines how many trillions of FloatingPointOperations the chip can perform in a second. The more the better. There is a different definition for different data types. For example, here are a few entries from the theoretical peak TFLOPS from [A100 spec](https://www.nvidia.com/en-us/data-center/a100/):

| Data type \ TFLOPS     | w/o Sparsity | w/ Sparsity |
| :--------------------  | -----------: | ----------: |
| FP32                   |         19.5 |         n/a |
| Tensor Float 32 (TF32) |          156 |         312 |
| BFLOAT16 Tensor Core   |          312 |         624 |
| FP16 Tensor Core       |          312 |         624 |
| FP8 Tensor Core        |          624 |        1248 |
| INT8 Tensor Core       |          624 |        1248 |

Notes:

* INT8 is measured in TeraOperations as it's not a floating operation.

* the term FLOPS could mean either the total number of FloatingPointOperations, e.g. when counting how many FLOPS a single Transformer iteration takes, and it could also mean FloatingPointOperations per second - so watch out for the context. When you read an accelerator spec it's almost always a per second definition. When model architectures are discussed it's usually just the total number of FloatingPointOperations.

So you can see that int8 is 2x faster than bf16 which in turn is 2x faster than tf32.

Moreover, the TFLOPS depend on the matrices size as can be seen from this table:

![nvidia-a100-matmul-tflops](images/nvidia-a100-matmul-tflops.png)

[source](https://developer.nvidia.com/blog/cuda-11-features-revealed/)

As you can see the difference in performance is non-linear due to [the tile and wave quantization effects](../../training/performance/README.md#tile-and-wave-quantization). Note the blue line in the graph corresponds to FP32 Tensor Core.

#### How To Calculate Theoretical TFLOPS

Theoretical peak FLOPS is what gets published on the accelerator's spec. And it's calculated as:

`Theoretical FLOPS = compute_unit_clock_speed * FLOPs_per_clock_cycle_per_compute_unit * num_compute_units`

where:
- `compute_unit_clock_speed` - how many times the compute unit clock ticks per second in Hz
- `flops_per_clock_cycle_per_compute_unit` - the number of floating point operations the compute unit can execute per clock cycle.
- `num_compute_units` - how many units there is in the device

FLOPs per clock cycle per compute unit is usually not published, but what one often finds is the FMAs per clock cycle per compute unit specs. FMA is Fused Multiply Add. And since 1 FMA is made of 2 FLOPs, we can expand the above formula to:

`Theoretical FLOPS = compute_unit_clock_speed * FMAs_per_clock_cycle_per_compute_unit * 2 * num_compute_units`

Let's validate that this formula checks out. Let's compute some BF16 (half precision) TFLOPS and compare to the published specs.

First, let's extract the necessary accelerator specs from [wiki](https://en.wikipedia.org/wiki/Hopper_(microarchitecture)#H100_accelerator_and_DGX_H100).

The tricky part was to find the FMAs ops per Tensor Core per clock cycle for BF16 (half precision). I found them [here](https://forums.developer.nvidia.com/t/how-to-calculate-the-tensor-core-fp16-performance-of-h100/244727/2). Most are coming from the [A100 whitepaper](https://images.nvidia.com/aem-dam/en-zz/Solutions/data-center/nvidia-ampere-architecture-whitepaper.pdf) (search the pdf for "FMA" and then choose the ones listed for the target precision you're after). The [H100 whitepaper](https://resources.nvidia.com/en-us-hopper-architecture/nvidia-h100-tensor-c) omitted a lot of specific FMA numbers, but included the multipliers wrt FMAs listed in the A100 whitepaper).

The clock speeds used in the following calculations and what each vendor's clock actually means, are collected in [Clock speed](#clock-speed).

**For NVIDIA @ BF16**:

For NVIDIA BF16 operations are performed by Tensor cores.

| Accelerator | Clock   | FMAs ops per Tensor Core per clock cycle | Tensor Cores | Spec TFLOPS | Notes |
| :---------  | ------: | ---------------------------------------: | -----------: | ----------: | ----: |
| H100 SXM    | 1830MHz |                                      512 |          528 |         989 |     1 |
| A100 SXM    | 1410MHz |                                      256 |          432 |         312 |     1 |

1. `Tensor Cores` is derived: 4 Tensor Cores per SM, times 132 SMs for H100 SXM and 108 SMs for A100 SXM.


Now let's do the math, by inserting the numbers from the table above into the last FMA-based formula:

- `1830*10**6 * 512 * 2 * 528 / 10**12 = 989.430` TFLOPS
- `1410*10**6 * 256 * 2 * 432 / 10**12 = 311.87` TFLOPS

Both calculated numbers match the published specs - 989 for H100 SXM and 312 for A100 SXM.

Note that this peak is an aggregate over the whole accelerator - `528` Tensor Cores is `4 x 132` SMs - so it is not what a single matmul achieves unless that matmul is large enough to occupy every SM. For why a part with more SMs does not automatically deliver more TFLOPS, see [Do more SMs give more TFLOPS?](../../training/performance/README.md#do-more-sms-give-more-tflops).

The H100 SXM clock above is 1830MHz, the Tensor Core clock that Table 3 of NVIDIA's [H100 white paper](https://resources.nvidia.com/en-us-hopper-architecture/nvidia-h100-tensor-c) gives for FP8, FP16, BF16 and TF32. The often quoted 1980MHz is the same table's clock for FP64 Tensor Core ops and for FP32 and FP64 work outside the Tensor Cores, and it doesn't work out: `1980*10**6 * 512 * 2 * 528 / 10**12 = 1070.530` TFLOPS, some 80 points above the spec. You could also recover 1830MHz from the spec TFLOPS by solving the [FMA-based formula](#how-to-calculate-theoretical-tflops) for the clock, dividing the FLOPS by all the other terms: `compute_unit_clock_speed = Theoretical FLOPS / (FMAs_per_clock_cycle_per_compute_unit * 2 * num_compute_units)`. With H100's 989TFLOPS, 512 FMAs per Tensor Core per clock cycle and 528 Tensor Cores, that is `989*10**12 / (512 * 2 * 528) / 10**6 = 1829.20` MHz, where `10**12` turns TFLOPS into FLOPS and `/ 10**6` turns Hz into MHz. Which is a useful trick in general - if a vendor publishes the TFLOPS but not the clock, or publishes a clock that doesn't reproduce their own TFLOPS, the formula tells you which number they actually used. The B200, GB200 and GB300 Tensor Core clocks in the [clock table](#clock-speed) were found this way.

**For AMD @ BF16**:

| Accelerator | Peak Engine Clock | FMAs ops per Matrix Core per clock cycle | Matrix Cores | Spec TFLOPS | Notes |
| :---------- | ----------------: | ---------------------------------------: | -----------: | ----------: | ----: |
| MI355X      |           2400MHz |                                      512 |         1024 |        2500 |     1 |
| MI350X      |           2200MHz |                                      512 |         1024 |        2300 |     1 |
| MI300X      |           2100MHz |                                      256 |         1216 |        1307 |       |
| MI250X      |           1700MHz |                                      128 |          880 |         383 |     2 |

1. AMD publishes `2.5 PFLOPS` for MI355X and `2.3 PFLOPS` for MI350X BF16 matrix, rounded to two significant digits - the formula gives ~2517 and ~2307.
2. AMD publishes the Matrix Core count for MI355X and MI350X (1024) and MI300X (1216), but not for MI250X, so its 880 is derived: 4 Matrix Cores per CU, times 220 CUs.

Let's calculate ourselves as before:

- `2400*10**6 * 512 * 2 * 1024 / 10**12 = 2516.6` TFLOPS - matches AMD's published `2.5 PFLOPS` within their own rounding
- `2200*10**6 * 512 * 2 * 1024 / 10**12 = 2306.9` TFLOPS - matches AMD's published `2.3 PFLOPS` for MI350X, the same silicon as MI355X at a lower clock
- `2100*10**6 * 256 * 2 * 1216 / 10**12 = 1307.4` TFLOPS - matches the published spec, even though most of the time you will see the rounded down `1300` TFLOPS in the literature.
- `1700*10**6 * 128 * 2 * 880 / 10**12 = 383.0` TFLOPS - matches the published spec exactly

Note the FMAs per Matrix Core doubling every CDNA generation - 128 on MI250X (CDNA2), 256 on MI300X (CDNA3), 512 on MI355X (CDNA4). Since the Matrix Core count barely moved (880 to 1216 to 1024), that per-core doubling is where almost all of the generational BF16 gain came from, not from more cores.

**For Intel @ BF16**:

Intel Gaudi uses MMEs to do BF16 `matmul`

| Accelerator | MME Clock | FMAs ops per MME per clock cycle | MMEs | Spec TFLOPS |
| :---------- | --------: | -------------------------------: | ---: | ----------: |
| Gaudi 2     |   1650MHz |                          256*256 |    2 |         432 |
| Gaudi 3     |   1600MHz |                          256*256 |    8 |        1677 |
|             |           |                                  |      |             |

Let's calculate ourselves as before:

- Gaudi 2: `1650*10**6 * 256*256 * 2 * 2 / 10**12 = 432.5` TFLOPS - matches the published spec
- Gaudi 3: `1600*10**6 * 256*256 * 2 * 8 / 10**12 = 1677` TFLOPS - note that this doesn't match the published spec in the whitepaper (1835TFLOPS), because in order to have 1835TFLOPS the clock has to be 1750MHz. i.e. the current incarnation of Gaudi3 is running at 1600MHz.

It should become obvious now that if your accelerator runs at a lower boost clock than the spec (e.g. overheating that leads to accelerator throttling) the expected TFLOPS will be lower than advertised.

To check the actual clock speed when your accelerator is under load see the [clock speed](#clock-speed) section.




#### TFLOPS comparison table

Let's look at the supported [dtypes](../../training/dtype.md) and the corresponding theoretical peak TFLOPS specs across the high end accelerators (w/o sparsity). Both tables are sorted by the bf16 column, and they share one set of notes, listed after them. The two FP4 columns are the two block-scaled FP4 formats: `mxfp4` is the OCP microscaling one, one power-of-two E8M0 scale per 32 elements, and `nvfp4` is NVIDIA's, one E4M3 scale per 16 elements plus a per-tensor FP32 scale - see [fp4 formats](../../training/dtype.md#fp4-formats) for which to use.

**Generally available:**

| Accelerator \ TFLOPS  | fp32  | tf32   | fp16 | bf16 | fp8   | int8 | fp6   | mxfp4 | nvfp4 | Notes |
| :-------------------- | ----: | -----: | ---: | ---: | ----: | ---: | ----: | ----: | ----: | ----: |
| NVIDIA Rubin SXM      | 130.0 | 2000.0 | 4000 | 4000 | 17500 |  250 | 17500 |     ? | 35000 |    26 |
| NVIDIA GB300 SXM      |  80.0 | 1250.0 | 2500 | 2500 |  5000 |  165 |  5000 | 15000 | 15000 |    24 |
| NVIDIA GB200 SXM      |  80.0 | 1250.0 | 2500 | 2500 |  5000 | 5000 |  5000 | 10000 | 10000 |    23 |
| AMD MI355X            | 157.3 |      ? | 2500 | 2500 |  5000 | 5000 | 10100 | 10100 |     X |    22 |
| Google TPU v7x        |     ? |      ? | 2307 | 2307 |  4614 |    ? |     ? |     ? |     ? |    25 |
| AMD MI350X            | 144.2 |      ? | 2300 | 2300 |  4600 | 4600 |  9200 |  9200 |     X |    22 |
| NVIDIA B300 SXM       |  80.0 | 1125.0 | 2250 | 2250 |  4500 |  154 |  4500 | 13500 | 13500 |    21 |
| NVIDIA B200 SXM       |  80.0 | 1125.0 | 2250 | 2250 |  4500 | 4500 |  4500 |  9000 |  9000 |    20 |
| Intel Gaudi3          | 229.0 |  459.0 |  459 | 1677 |  1677 |    V |     X |     X |     X |  8,19 |
| AMD MI325X            | 163.4 |  653.7 | 1300 | 1300 |  2610 | 2600 |     X |     X |     X |    18 |
| AMD MI300X            | 163.4 |  653.7 | 1300 | 1300 |  2610 | 2600 |     X |     X |     X |    17 |
| NVIDIA H200 SXM       |  67.0 |  494.5 |  989 |  989 |  1979 | 1979 |     X |     X |     X |    16 |
| NVIDIA H100 SXM       |  67.0 |  494.5 |  989 |  989 |  1979 | 1979 |     X |     X |     X | 12,15 |
| NVIDIA GH200 SXM      |  67.0 |  494.5 |  989 |  989 |  1979 | 1979 |     X |     X |     X |    14 |
| Google TPU v6e        |     ? |      ? |  918 |  918 |   918 | 1836 |     X |     X |     X |    13 |
| NVIDIA H200 NVL       |  60.0 |  417.5 |  835 |  835 |  1670 | 1670 |     X |     X |     X |    29 |
| NVIDIA H100 PCIe      |  51.0 |  378.0 |  756 |  756 |  1513 | 1513 |     X |     X |     X |    12 |
| AWS Trainium3         | 183.0 |  671.0 |  671 |  671 |  2517 |    ? |     ? |  2517 |     X |    31 |
| AWS Trainium2 / Ultra | 181.0 |  667.0 |  667 |  667 |  1299 |    X |     X |     X |     X |    11 |
| Google TPU v5p        |     X |      X |    X |  459 |     X |  918 |     X |     X |     X |    10 |
| Intel Gaudi2          |     V |      V |    V |  432 |   865 |    V |     X |     X |     X |   8,9 |
| AMD MI250X            |  47.9 |      X |  383 |  383 |     X |  383 |     X |     X |     X |     7 |
| NVIDIA L40S           |  91.6 |  183.0 |  362 |  362 |   733 |  733 |     X |     X |     X |     6 |
| AMD MI250             |  45.3 |      X |  362 |  362 |     X |  362 |     X |     X |     X |     5 |
| NVIDIA A100 SXM       |  19.5 |  156.0 |  312 |  312 |     X |  624 |     X |     X |     X |     4 |
| NVIDIA A100 PCIe      |  19.5 |  156.0 |  312 |  312 |     X |  624 |     X |     X |     X |   3,4 |
| Google TPU v4         |     X |      X |    X |  275 |     X |  275 |     X |     X |     X |     2 |
| Google TPU v5e        |     X |      X |    X |  197 |     X |  394 |     X |     X |     X |     1 |

**Announced, availability not confirmed:**

| Accelerator \ TFLOPS | fp32  | tf32   | fp16 | bf16 | fp8   | int8 | fp6   | mxfp4 | nvfp4 | Notes |
| :------------------- | ----: | -----: | ---: | ---: | ----: | ---: | ----: | ----: | ----: | ----: |
| AMD MI455X           | 315.0 |      ? | 5000 | 5000 | 10000 | 5000 | 10000 | 20000 |     X |    27 |
| Huawei Ascend 950DT  |     X |      X |  486 |  486 |   919 |    X |     X |  1783 |     X |    28 |
| Intel GPU D270       |  20.5 |      ? |    ? |    ? |  1300 |    ? |     X |  2622 |     X |    30 |

Notes and sources - the `Notes` column of both tables points here. Numbers run from the oldest hardware upward, so anything new gets the next number and lands at the end of this list:

1. [Google Cloud TPU v5e documentation](https://docs.cloud.google.com/tpu/docs/v5e)
2. [Google Cloud TPU v4 documentation](https://docs.cloud.google.com/tpu/docs/v4)
3. Oddly NVIDIA A100 PCIe and SXM revisions [spec](https://www.nvidia.com/en-us/data-center/a100/) are reported to have the same TFLOPS, which is odd considering the SXM version uses 30% more power and uses a 5% faster HBM.
4. [NVIDIA A100 specifications](https://www.nvidia.com/en-us/data-center/a100/) - covers both the SXM and PCIe rows
5. [AMD Instinct MI250 specifications](https://www.amd.com/en/products/accelerators/instinct/mi200/mi250.html)
6. [NVIDIA L40S specifications](https://www.nvidia.com/en-us/data-center/l40s/)
7. [AMD Instinct MI250X specifications](https://www.amd.com/en/products/accelerators/instinct/mi200/mi250x.html)
8. Intel Gaudi2 and 3 only have partial TFLOPS [specs](https://www.intel.com/content/www/us/en/content-details/817486/intel-gaudi-3-ai-accelerator-white-paper.html) published, but it does support FP32, TF32, BF16, FP16 & FP8, INT8 and INT16. These numbers are for MME (Matrix) compute.
9. [Intel Gaudi 2 AI accelerator white paper](https://www.intel.com/content/www/us/en/content-details/839363/intel-gaudi-2-ai-accelerators-white-paper.html)
10. [Google Cloud TPU v5p documentation](https://docs.cloud.google.com/tpu/docs/v5p)
11. Trainium2 also supports FP8/FP16/BF16/TF32 @ 2563TFLOPS w/ 4:1 sparsity. See [AWS Trainium2 architecture documentation](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/about-neuron/arch/neuron-hardware/trainium2.html).
12. [NVIDIA H100 specifications](https://www.nvidia.com/en-us/data-center/h100/) - covers both the SXM and PCIe rows
13. [Google Cloud TPU v6e documentation](https://docs.cloud.google.com/tpu/docs/v6e)
14. GH200 is one Hopper GPU and a Grace CPU in one package; the table lists the GPU's specs w/o sparsity. See [NVIDIA GH200 Grace Hopper Superchip specifications](https://www.nvidia.com/en-us/data-center/grace-hopper-superchip/).
15. I didn't include `NVIDIA H100 dual NVL` as it's, well, 2x GPUs - so it won't be fair - it's the same FLOPS as H100 but 2x everything, plus at has a bit more memory (94GiB per chip, as compared to 80GiB H100) and the memory is a bit faster.
16. H200 is the same as H100 but has 141GiB vs 80GiB of HBM memory, and its memory is faster, HBMe@4.8TBps vs HBM@3.35TBps - so basically H200 solves the memory-bandwidth and memory-capacity bottlenecks of H100. See [NVIDIA H200 specifications](https://www.nvidia.com/en-us/data-center/h200/).
17. [AMD Instinct MI300X specifications](https://www.amd.com/en/products/accelerators/instinct/mi300/mi300x.html)
18. MI325X is the same compute as MI300X, but has more memory and more power (more efficient compute). See [AMD Instinct MI325X specifications](https://www.amd.com/en/products/accelerators/instinct/mi300/mi325x.html).
19. Gaudi3 as of 2026-08 is running at 1600MHz (MME) and not the planned 1750MHz, therefore its BF16 TFLOPS are 1677 and not 1835 as per whitepaper spec. Same goes for fp8 which runs at the same TFLOPS as BF16.
20. [NVIDIA DGX B200 datasheet](https://resources.nvidia.com/en-us-dgx-systems/dgx-b200-datasheet) - `FP4 Tensor Core: 144|72` petaFLOPS sparse|dense for 8 GPUs, so 9000 dense per GPU; the [HGX page](https://www.nvidia.com/en-us/data-center/hgx/) agrees (read 2026-10-02). NVIDIA publishes a single FP4 rate for Blackwell, which its GB200 NVL72 page labels `NVFP4`, and the tensor cores run both FP4 formats through the same `tcgen05.mma.kind::mxf4nvf4` instruction at the same rate (see the [CUTLASS Blackwell docs](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/blackwell_functionality.html)), so the `mxfp4` and `nvfp4` columns of every NVIDIA Blackwell row carry the same number.
21. [NVIDIA DGX B300 datasheet](https://resources.nvidia.com/en-us-dgx-systems/dgx-b300-datasheet) - `FP4 Tensor Core 144|108` PFLOPS sparse|dense for 8 GPUs, so 13500 dense per GPU, the "1.5x dense FP4" over B200 the datasheet advertises; the [HGX page](https://www.nvidia.com/en-us/data-center/hgx/) agrees (read 2026-10-02). The 15000 often quoted for B300 is GB300's per-GPU figure. `int8` is half the 307 sparse of the [Blackwell Ultra datasheet](https://resources.nvidia.com/en-us-blackwell-architecture/blackwell-ultra-datasheet). Table 3 of the [Blackwell technical brief](https://resources.nvidia.com/en-us-blackwell-architecture/blackwell-architecture-technical-brief) gives 150, which agrees to two digits, but the [HGX page](https://www.nvidia.com/en-us/data-center/hgx/)'s 3000 sparse for 8 GPUs gives about 188 per GPU. So B300's int8 is about 24-30x below B200's 4500.
22. [AMD Instinct MI355X specifications](https://www.amd.com/en/products/accelerators/instinct/mi350/mi355x.html) - these are AMD's dense figures. AMD also publishes `with Structured Sparsity` variants at exactly 2x - 10.1PFLOPS for OCP-FP8 and 5PFLOPS for FP16 matrix - so a 10.1PFLOPS fp8 number quoted elsewhere is the sparse one, not this table's. The `fp6` and `fp4` entries carry no sparsity qualifier on AMD's page and are dense. [MI350X](https://www.amd.com/en/products/accelerators/instinct/mi350/mi350x.html) is the same silicon at 2200MHz and 1000W, with everything scaled by the clock ratio (~144 vs ~157 fp32): AMD publishes 2.3PFLOPS FP16 and BF16, 4.6PFLOPS OCP-FP8 and INT8, and 9.2PFLOPS MXFP6 and MXFP4, all dense, with the same 2x `with Structured Sparsity` variants.
23. Since GB200 is 2x B200 chips the table includes TFLOPS per chip for a fair comparison - you'd 2x it for the real GB200 - it also seems to run the B200 chips a bit faster so higher specs than standalone B200. This also means that instead of your typical 8-GPU node, with GB200 you will get a 4-GPU node instead (but it'd be the equivalent of 8x B200 w/ an additional ~10% faster compute). See [NVIDIA GB200 NVL72 specifications](https://www.nvidia.com/en-us/data-center/gb200-nvl72/).
24. Per GPU, GB300 is GB200 with faster fp4, ~30x slower int8, more memory and 1400W vs 1200W max power. Likely faster at bf16/fp8 too: B300 (1100W vs 1000W) has B200's specs yet measured 6-13% faster [MAMF/MSMF](#maximum-achievable-and-sustainable-matmul-flops-comparison-table). See [NVIDIA GB300 NVL72 specifications](https://www.nvidia.com/en-us/data-center/gb300-nvl72/). `int8` is half the sparse 330 TOPS of the [Blackwell Ultra datasheet](https://resources.nvidia.com/en-us-blackwell-architecture/blackwell-ultra-datasheet); the [Blackwell technical brief](https://resources.nvidia.com/en-us-blackwell-architecture/blackwell-architecture-technical-brief)'s GB300 NVL72 total of 12 petaOPS dense gives 167 per GPU.
25. [Google Cloud TPU v7x documentation](https://docs.cloud.google.com/tpu/docs/tpu7x) - Generally available since 2026-03-31, per the [Cloud TPU release notes](https://docs.cloud.google.com/tpu/docs/release-notes). Only fp16, bf16 and fp8 are published; the rest of the row is `?` because Google has not stated those numbers.
26. [NVIDIA Vera Rubin NVL72 specifications](https://www.nvidia.com/en-us/data-center/vera-rubin-nvl72/) - the single Rubin GPU column, except `int8`, which is the dense figure from the Rubin GPU specifications on the [HGX page](https://www.nvidia.com/en-us/data-center/hgx/). NVIDIA publishes no MXFP4 rate for Rubin.
27. AMD's MI455X figures come from its [product page](https://www.amd.com/en/products/accelerators/instinct/mi400/mi455x.html), read on 2026-08-06. `fp32` 315, `fp16` 5000, `bf16` 5000 and `int8` 5000 are AMD's own dense numbers. `fp8`, `fp6` and `fp4` are halved from the 20100, 20100 and 40300 that AMD publishes, because those three are almost certainly with-sparsity figures that AMD did not declare as such: it labels the sparsity variants of FP16, BF16 and INT8 explicitly on the same page, all at 10100, and taking the three unlabelled numbers at face value would make fp8 4x bf16 where every other accelerator here is 2x - MI355X runs 2500, 5000, 10100. Halving restores that doubling exactly. AMD publishes no TF32 figure for this part, hence `?`. All of it remains AMD Performance Labs projections carrying "Results subject to change when products are released in market".
28. Ascend 950DT figures are from the Atlas 950 SuperPoD product-spec table on [Ascend Community](https://www.hiascend.com/en/hardware/cluster?tag=950) (read 2026-08-10): `114.1 / 58.8 / 31.1` PFLOPS @ `mxFP4` / `mxFP8/HiF8` / `FP16/BF16` for **64×** Ascend 950DT, divided by 64 → **1783 / 919 / 486**. Do not mix with the 1024-card SuperPoD totals on the Chinese page (those give ~1953 / 977 mxFP4/mxFP8 and no bf16). The `fp8` column is Huawei's single published `mxFP8/HiF8` rate; [HiF8](https://arxiv.org/abs/2409.16626) is tapered-precision, not OCP E4M3/E5M2, so the chapter's `e`/`m` dtype decoder does not apply to it. Unpublished columns are `X`.
29. H200 NVL is the PCIe card version of the H200: the same chip and the same 141GB of HBM3e at 4.8TBps as the H200 SXM, but with a 600W power limit instead of 700W, and NVIDIA rates its compute about 16% lower. The `tf32`, `fp16`, `bf16`, `fp8` and `int8` columns are half of the 835 / 1671 / 1671 / 3341 / 3341 that NVIDIA publishes with sparsity, rounded down like the H200 SXM row. Its NVLink connects only 2 or 4 cards through a bridge, at 900GBps per GPU, and GPUs in different bridge groups talk over PCIe Gen5 at 128GBps - unlike the H200 SXM, where NVSwitch connects all 8 GPUs of the node. See [NVIDIA H200 specifications](https://www.nvidia.com/en-us/data-center/h200/).
30. Intel GPU D270 (code-named Crescent Island) is the first product in Intel's Xe3P-based GPU D-series - an inference-only data-center accelerator (32 Xe3P cores, 256 XMX matrix engines, 32MB L2), announced at OCP 2026 (2026-10-12) with customer sampling in H2-2026. The Xe3P XMX natively supports the full precision ladder - FP64, FP32, TF32, FP16, BF16, dual-format FP8 (E4M3/E5M2), FP4, the OCP MX formats (MXFP4/MXFP8) and int8/int4 - so the `?` cells here mean "supported, rate unpublished", not "unsupported". Intel's publicly published compute figure is `1.3 PFLOPS` of **dense** FP8 (no structured sparsity), hence `fp8` 1300. Intel's product spec also gives **dense** `mxfp4` = 2622 TFLOPS (2x FP8) and vector `fp32` = 20.5 TFLOPS (vector FP64 is 10.2, which has no column here); these two are official Intel figures but are not yet on any public page, so they carry no source link - they are vendor specs, not estimates. Every other supported format (`tf32`, `fp16`, `bf16`, `int8`) stays `?` until Intel publishes official rates (no estimates are carried in the table). `fp6` is `X` (absent from Intel's format list) and `nvfp4` is `X` because the part implements the OCP microscaling fp4 (`mxfp4`), not NVIDIA's nvfp4. See [Intel GPU D-series](#intel-gpu-d-series-crescent-island), [Intel newsroom](https://www.intel.com/content/www/us/en/newsroom/news/artificial-intelligence/intel-accelerates-open-infrastructure-agentic-ai-era.html), [Tom's Hardware](https://www.tomshardware.com/tech-industry/artificial-intelligence/intels-crescent-island-ai-accelerator-officially-powers-new-gpu-d-series-products-chip-delivers-1-3-peak-pflops-of-fp8-compute-and-1-5-tb-s-of-memory-bandwidth) (all read 2026-10-15).
31. [AWS Trainium3 architecture documentation](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/platforms/arch/neuron-hardware/trainium3.html). The `fp8` cell is MXFP8, which runs in "quad performance mode"; plain FP8 runs in "double performance mode", for which AWS gives no figure. `int8` and `fp6` aren't published.
General notes:

* int8 is measured in TeraOperations as it's not a floating operation.

* if you find numbers that are double of the above - it usually means with sparsity (which at the moment almost nobody can benefit from as our matrices are dense).

* when looking at specs be very careful at which numbers you're reading - many vendors often publish TFLOPS with sparsity, as they are ~2x bigger, but if they even indicate this they often do it in small print. I had to ask NVIDIA to add a note to their H100 spec that those numbers were w/ sparsity as they originally didn't mention this important technical fact. And 99% of the time as of 2026-08 you will be not using sparsity and thus the actual theoretical TFLOPS that you care for most of the time are w/o sparsity (i.e. the table above).

* also beware that if accelerator A publishes a higher TFLOPS than accelerator B, it doesn't mean A is faster. These are theoretical numbers which not only can never be achieved in practice - the actual TFLOPS efficiency [Hardware FLOPS Utilization](../../training/performance/README.md#mfu-vs-hfu) (HFU) can vary a lot from vendor to vendor or even for the same vendor's different accelerator architectures.



<a id="maximum-achievable-flops"></a>

#### Maximum Achievable and Sustainable FLOPS

The problem with the advertised theoretical peak FLOPS is that they are **very** theoretical and can't be achieved in practice even if all the perfect conditions have been provided. Each accelerator has its own realistic FLOPS which is not advertised and there are anecdotal community reports that do their best to find the actual best value, but I'm yet to find any official reports.

If you find solid reports (papers?) showing the actual TFLOPS one can expect from one or more of the high end accelerators discussed in this chapter please kindly submit a PR with this information. The key is to have a reference to a source that the reader can validate the proposed information with.

To provide a numerical sense to what I'm talking about let's take an A100 with its 312TFLOPS bf16 peak performance in the specs of this card. Until the invention of FlashAttention it was known that 150TFLOPS was close to the highest one could get for fp16/bf16 mixed precision training regime. And with FlashAttention it's around 180+TFLOPS. This is, of course, measured for training LLMs where the network and IO are involved which create additional overheads. So here the maximum achievable peak performance probably lays somewhere between 200 and 300TFLOPS.

You could measure the actual achievable peak TFLOPS by doing a perfectly aligned max-size matrices `matmul` measured on a single accelerator. You can use [Maximum Achievable and Sustainable Matmul FLOPS finder](benchmarks/README.md#maximum-achievable-and-sustainable-matmul-flops-finder) to reproduce the results. But, of course, this will only tell you how well your given accelerator and its software stack do `matmul` - depending on the workload this might be all you need to know, or not.

MAMF stands for [Maximum Achievable Matmul FLOPS](#maximum-achievable-and-sustainable-matmul-flops-comparison-table), which is a term coined by yours truly, and MSMF for Maximum Sustainable Matmul FLOPS - what the accelerator holds once it is saturated at its power limit. Both are very practical for those who do performance optimization work.

<a id="maximum-achievable-matmul-flops-comparison-table"></a>

#### Maximum Achievable and Sustainable Matmul FLOPS comparison table

The following measurements are for `matmul` with BF16, FP8 and FP4 inputs (no sparsity) TFLOPS (see [Maximum Achievable and Sustainable FLOPS](#maximum-achievable-and-sustainable-flops) for what MAMF and MSMF stand for). **MAMF** is the short boost-clock burst; **MSMF** is what it holds once the chip is saturated at its power limit — use MSMF for training throughput. `—` means MSMF is not measured yet. Sorted by MAMF %. Reproduce with the [MAMF finder](benchmarks/README.md#maximum-achievable-and-sustainable-matmul-flops-finder).

**BF16**:

| Accelerator      | MAMF | MSMF | Theory | MAMF<br>% | MSMF<br>% | Sib<br>lings | Shape MxNxK<br>(MAMF) | torch<br>version     | Notes |
| :--------------- | ---: | ---: | -----: | --------: | --------: | :----------- | :-------------------- | :------------------- | ----: |
| Intel Gaudi 2    |  419 |    — |    432 |     97.0% |         — | no           | 14336x15360x2048      | 2.6.0+hpu_1.21.2-76  |     1 |
| NVIDIA A100 PCIe |  285 |  258 |    312 |     91.3% |     82.7% | no           | 18432x1536x30720      | 2.14.1+cu130         |     2 |
| NVIDIA H200 NVL  |  761 |  665 |    835 |     91.1% |     79.6% | yes          | 2816x1536x30720       | 2.14.1+cu132         |       |
| NVIDIA B300 SXM  | 1955 | 1522 |   2250 |     86.9% |     67.6% | yes          | 6656x9472x4096        | 2.14.0+cu130         |     4 |
| NVIDIA A100 SXM  |  271 |    — |    312 |     86.9% |         — | no           | 1024x10240x5120       | 2.6.0+cu126          |       |
| NVIDIA H100 SXM  |  853 |  786 |    989 |     86.2% |     79.5% | yes          | 2816x1536x40960       | 2.12.0a0 (NGC 26.04) |    17 |
| NVIDIA H200 SXM  |  850 |  755 |    989 |     85.9% |     76.3% | yes          | 1536x2816x40960       | 2.14.0+cu130         |     3 |
| NVIDIA GH200 SXM |  829 |    — |    989 |     83.8% |         — | no           | 1024x15360x4096       | 2.6.0+cu126          |     5 |
| NVIDIA B200 SXM  | 1737 | 1439 |   2250 |     77.2% |     64.0% | yes          | 4096x8192x3072        | 2.14.0+cu130         |     6 |
| Intel Gaudi 3    | 1243 |    — |   1677 |     74.1% |         — | no           | 16384x4096x768        | 2.6.0+hpu_1.21.4-3   |     1 |
| NVIDIA GB200 SXM | 1822 |    — |   2500 |     72.9% |         — | no           | 4096x9728x2048        | 2.10.0+cu130         |       |
| AMD MI355X       | 1565 |    — |   2500 |     62.6% |         — | no           | 12288x8192x8192       | 2.8.0+rocm7.0.2      |     7 |
| AMD MI350X       | 1411 | 1195 |   2300 |     61.3% |     52.0% | yes          | 4608x4096x7168        | 2.13.0+rocm10.0.0    |     8 |
| AMD MI325X       |  785 |  787 |   1300 |     60.4% |     60.5% | no           | 9216x9728x8192        | 2.9.1+rocm7.2.1      |     9 |
| AMD MI300X       |  634 |  616 |   1300 |     48.8% |     47.4% | yes          | 6144x4864x8192        | 2.13.0+rocm10.0.0    |    10 |


**FP8 (`float8_e4m3fn`)**:

| Accelerator      | MAMF | MSMF | Theory | MAMF<br>% | MSMF<br>% | Sib<br>lings | Shape MxNxK<br>(MAMF) | torch<br>version     | Notes |
| :--------------- | ---: | ---: | -----: | --------: | --------: | :----------- | :-------------------- | :------------------- | ----: |
| Intel Gaudi 2    |  827 |    — |    865 |     95.6% |         — | no           | 6144x11264x5120       | 2.6.0+hpu_1.21.2-76  |     1 |
| NVIDIA B300 SXM  | 3755 | 2976 |   4500 |     83.4% |     66.1% | yes          | 3072x18944x8192       | 2.14.0+cu130         |    11 |
| NVIDIA H200 NVL  | 1366 | 1160 |   1670 |     81.8% |     69.5% | yes          | 1536x2816x40960       | 2.14.1+cu132         |       |
| NVIDIA H100 SXM  | 1535 | 1364 |   1979 |     77.6% |     68.9% | yes          | 1280x16896x16384      | 2.12.0a0 (NGC 26.04) |    17 |
| NVIDIA GH200 SXM | 1535 |    — |   1979 |     77.6% |         — | no           | 1024x14336x14336      | 2.6.0+cu126          |     5 |
| NVIDIA H200 SXM  | 1525 | 1354 |   1979 |     77.1% |     68.4% | yes          | 1280x16896x16384      | 2.14.0+cu130         |    12 |
| Intel Gaudi 3    | 1290 |    — |   1677 |     76.9% |         — | no           | 16640x1536x3072       | 2.6.0+hpu_1.21.4-3   |     1 |
| NVIDIA B200 SXM  | 3350 | 2788 |   4500 |     74.4% |     62.0% | yes          | 6912x19968x1024       | 2.14.0+cu130         |    13 |
| NVIDIA GB200 SXM | 3616 |    — |   5000 |     72.3% |         — | no           | 19456x5120x1536       | 2.10.0+cu130         |       |
| AMD MI325X       | 1464 | 1431 |   2600 |     56.3% |     55.0% | no           | 9216x4864x8192        | 2.9.1+rocm7.2.1      |    18 |
| AMD MI300X       | 1230 | 1182 |   2600 |     47.3% |     45.5% | yes          | 6144x4864x12288       | 2.13.0+rocm10.0.0    |    14 |


**FP4 (`nvfp4`, `mxfp4`)**:

| Accelerator     | Format | MAMF | MSMF | Theory | MAMF<br>% | MSMF<br>% | Sib<br>lings | Shape MxNxK<br>(MAMF) | torch<br>version | Notes |
| :-------------- | :----- | ---: | ---: | -----: | --------: | --------: | :----------- | :-------------------- | :--------------- | ----: |
| NVIDIA B200 SXM | nvfp4  | 6746 | 5627 |   9000 |     75.0% |     62.5% | yes          | 2816x18944x14336      | 2.14.0+cu130     |    15 |
| NVIDIA B200 SXM | mxfp4  | 6183 | 5222 |   9000 |     68.7% |     58.0% | yes          | 2048x18944x16384      | 2.14.0+cu130     |    16 |
| NVIDIA B300 SXM | nvfp4  | 9083 | 7428 |  13500 |     67.3% |     55.0% | yes          | 18944x4096x12288      | 2.14.1+cu132     |    19 |
| NVIDIA B300 SXM | mxfp4  | 6710 | 5731 |  13500 |     49.7% |     42.5% | yes          | 1536x18944x40960      | 2.14.0+cu130     |    20 |


Caveat emptor: these numbers come from `mamf-finder.py --search auto` (or a grid confirm of the same or equivalent shapes), using the software stack available at measurement time. The rows with `Siblings` = `yes` were measured with [`mamf-finder-all-gpus.py`](benchmarks/mamf-finder-all-gpus.py), which runs `mamf-finder.py` on each GPU of the node in turn while all the others run a continuous matmul, the way they all compute at once in training, and reports the median GPU. The rows with `Siblings` = `no` are one GPU measured alone with its siblings idle; on a board whose GPUs share power and cooling that can read higher than the same GPU sustains in a busy node. Re-run on your setup for numbers that are true to your box — they are a rough estimate, not absolute. As software improves they climb toward the theoretical spec, so ideally re-measure every 6 months or so.

**How precise these numbers are:** the measurements vary, so don't read any row as an exact value - and most of the variation is between chips, not between runs. Two examples, not an account of every row: on an 8x H200 node every GPU ran the same MSMF shape at the same 685–688 W, yet they sustained 745–765 TFLOPS, and the faster GPUs ran at higher clocks - 1860 MHz on the slowest against 1913 MHz on the fastest; on an 8x B200 node the same test gave 1421–1460 TFLOPS at 978–987 W, with clocks of 1399 against 1438 MHz. At the same power a better chip holds a higher clock - the [silicon lottery](#silicon-lottery) - and on these nodes cooling added little: every GPU was held back by its power cap, not its temperature, and the 8–11°C between the hottest and coolest GPUs accounted for under a tenth of their clock gap (see [Cooling](#cooling)). Rerunning the same GPU typically moved its numbers by under 1%, and by 2.2% at most. So a `Siblings` = `yes` row describes the median GPU of one node and a `Siblings` = `no` row one GPU, measured with the software of its day, and another node, driver or `torch` version will move it; other GPUs may vary by different amounts, so treat a gap of a few percent between two rows, or between a row and your own measurement, as noise rather than a real difference.

Notes — the `Notes` column of all three tables points here:

1. Intel Gaudi 2 and Intel Gaudi 3 (both tables): `PT_HPU_LAZY_MODE=1`
2. NVIDIA A100 PCIe, BF16: 80GB, 300 W; the median of 3 runs; MAMF @ 1395 MHz; MSMF 258 @ 2304x1536x6144, ~299 W @ 1326 MHz
3. NVIDIA H200 SXM, BF16: MAMF ~148–167 W @ 1980 MHz; MSMF 755 @ 1536x2816x6144, ~685–688 W @ 1860–1918 MHz, 63–71°C
4. NVIDIA B300 SXM, BF16: B300 SXM6 AC 1100 W; MAMF ~281–310 W @ 2032 MHz; MSMF 1522 @ 2560x18944x3584, ~1064–1075 W @ 1383–1445 MHz, 57–72°C
5. NVIDIA GH200 SXM (both tables): 900W 141GiB HBM3e version
6. NVIDIA B200 SXM, BF16: MAMF ~274–300 W @ 1965 MHz; MSMF 1439 @ 3072x18944x4608, ~978–987 W @ 1399–1443 MHz, 61–74°C
7. AMD MI355X, BF16: `PYTORCH_TUNABLEOP_ENABLED=0`
8. AMD MI350X, BF16: `PYTORCH_TUNABLEOP_ENABLED=1`, 1000 W; the `amdsmi` sample of ~340 W @ 2181 MHz lags the MAMF burst, as on MI300X (note 10); MSMF 1195 @ 4096x4096x8192, 1000 W, 74–100°C. This node's cooling limited its MSMF: the 4 GPUs at 74–77°C held 1212–1274 at the 1000 W cap, the 4 at 95–100°C 898–1177, one of them throttling below the cap at 100°C, so a well-cooled node may read higher. Measured by [Amy Sartran](https://github.com/stas00/ml-engineering/pull/143#issuecomment-6049652037).
9. AMD MI325X, BF16: `PYTORCH_TUNABLEOP_ENABLED=1`, `numa_balancing=0`, 1000 W. MSMF 787 @ 9216x9728x8192, 1000 W @ 1577 MHz, 73°C.
10. AMD MI300X, BF16: `PYTORCH_TUNABLEOP_ENABLED=1`, 750 W; MAMF is not a boost burst - the card reaches its 750 W cap within the first ~4 ms kernel, and the `amdsmi` sample of ~198 W @ 2088 MHz lags it and reads close to idle (~180 W @ 2095 MHz); MSMF 616 @ 9216x9728x8192, 750 W @ 1203–1261 MHz, 77–89°C. Measured by [Amy Sartran](https://github.com/stas00/ml-engineering/pull/143#issuecomment-6049652037).
11. NVIDIA B300 SXM, FP8: MAMF ~284–301 W @ 2032 MHz; MSMF 2976 @ 2816x18944x6144, ~1058–1075 W @ 1359–1411 MHz, 59–74°C
12. NVIDIA H200 SXM, FP8: MAMF ~154–163 W @ 1980 MHz; MSMF 1354 @ 1536x2816x10240, ~683–689 W @ 1767–1848 MHz, 63–72°C
13. NVIDIA B200 SXM, FP8: MAMF ~270–312 W @ 1965 MHz; MSMF 2788 @ 3072x18944x6144, ~975–982 W @ 1399–1447 MHz, 61–73°C
14. AMD MI300X, FP8: `float8_e4m3fnuz`, `PYTORCH_TUNABLEOP_ENABLED=1`, 750 W; MAMF is not a boost burst, as in note 10; MSMF 1182 @ 8192x4864x4096, 750 W @ 1322–1378 MHz, 73–86°C. Measured by [Amy Sartran](https://github.com/stas00/ml-engineering/pull/143#issuecomment-6049652037).
15. NVIDIA B200 SXM, nvfp4: one `float8_e4m3fn` scale per 16 elements; MAMF ~281–323 W @ 1965 MHz; MSMF 5627 @ 18944x3328x12288, ~983–991 W @ 1489–1521 MHz, 60–73°C. Theory is NVIDIA's single dense FP4 figure, see the B200 note under the [TFLOPS comparison table](#tflops-comparison-table). At 75.0% / 62.5% of it, nvfp4 tracks this GPU's FP8 row (74.4% / 62.0%), i.e. it delivers the full 2x over FP8 that the spec promises.
16. NVIDIA B200 SXM, mxfp4: one `float8_e8m0fnu` scale per 32 elements; MAMF ~279–320 W @ 1965 MHz; MSMF 5222 @ 2048x18944x20480, ~975–988 W @ 1452–1505 MHz, 60–73°C. It trails nvfp4 by 7–8% on both MAMF and MSMF although NVIDIA quotes one FP4 rate for both and mxfp4 carries half as many scales, which points at the software path rather than the hardware: torch 2.14's `_scaled_mm` doesn't accept mxfp4, so `mamf-finder.py` runs it through `torch._scaled_mm_v2`, the op behind `torch.nn.functional.scaled_mm`.

17. NVIDIA H100 SXM (both tables): median across eight 80 GB GPUs with sibling load, 700 W per GPU, NGC 26.04, CUDA 13.2. BF16 MSMF 786 @ 2816x1536x8192, 650-685 W @ 1958-1980 MHz, 53-65°C. FP8 MSMF 1364 @ 1536x2816x12288, 667-681 W @ 1902-1974 MHz, 52-63°C.
18. AMD MI325X, FP8: `float8_e4m3fnuz`, `PYTORCH_TUNABLEOP_ENABLED=1`, `numa_balancing=0`, 1000 W. MSMF 1431 @ 9216x4864x8192, 1000 W @ 1528 MHz, 74°C.
19. NVIDIA B300 SXM, nvfp4: one `float8_e4m3fn` scale per 16 elements; B300 SXM6 AC 1100 W; MAMF ~274–300 W @ 2032 MHz; MSMF 7428 (median GPU; 6 of the 8 GPUs reached their MSMF at 18944x4096x12288, GPUs 0 and 4 at 3584x18944x12288), ~1068–1076 W @ 1357–1441 MHz, 58–74°C. torch 2.14.1+cu132 ships cuBLAS 13.4, which runs it on an `sm103` kernel using B300's faster `sm_103a` FP4 path; the cuBLAS 13.1 in torch 2.14.0+cu130 picks an `sm100` one, which reached a MAMF / MSMF of only 7526 / 6410 with an earlier version of the finder, so that gap wasn't measured on equal terms.
20. NVIDIA B300 SXM, mxfp4: one `float8_e8m0fnu` scale per 32 elements; MAMF ~279–322 W @ 2032 MHz; MSMF 5731 @ 2048x18944x18432, ~1069–1077 W @ 1479–1550 MHz, 56–71°C. It runs on torch's own `sm100` kernel rather than cuBLAS's, so B300's faster `sm_103a` FP4 path isn't used with either torch 2.14.0+cu130 or 2.14.1+cu132.

General notes:

- For the full set of theoretical ones see [Theoretical accelerator TFLOPS](#tflops-comparison-table)
- `MAMF %` / `MSMF %` are `MAMF/Theory*100` and `MSMF/Theory*100`
- While `mean` is probably what most users are interested in, the script reports `max`, `median` and `mean` - should you want the other numbers.
- The `Shape` column is the MAMF shape; the MSMF shape, its power, its clock and the GPU temperature are in the numbered notes. There are usually many shapes with near-identical performance — these are listed for reproducibility.
- `Siblings` = `yes`: every GPU of the node was measured while all the others ran a continuous matmul, and MAMF and MSMF are the median GPU. `Siblings` = `no`: one GPU measured alone, with its siblings idle. How `mamf-finder.py` measures either is explained [here](benchmarks/README.md#maximum-achievable-and-sustainable-matmul-flops-finder).
- If you get a much lower performance than the numbers in this table, check that the target hardware has an adequate cooling, if the accelerator is overheated it'd usually throttle its performance down. And, of course, the assumption here is that the power supply matches the spec. The latter is rarely a problem in data centers, but bad cooling is not unheard of.
- Which software you use can make a huge difference - e.g., with MI300X I clocked 450TFLOPS using ROCm-6.1, but as you can see there was a dramatic improvement in ROCm-6.2 where it jumped a whooping additional 300TFLOPS up. BLAS library type/version may have a big impact as well.
- Then there are various system optimizations - e.g. in the case of MI300X disabling numa_balancing in the kernel settings is a must.
- Rows are not always exactly comparable with each other. Each is the best shape found for *that* accelerator, and often on a different `torch`/CUDA or ROCm version, so any gap between two rows mixes hardware, shape and software. But it's a good enough of indication to compare with the theoretical spec. As software evolves remeasuring is needed and likely to give better results, but yours truly doesn't have access to all the GPUs, especially the older ones, thus contributions are very welcome. See [How to report MAMF/MSMF entries](benchmarks/README.md#how-to-report-mamfmsmf-entries) for how to measure and submit a row.
- Of the rows with an MSMF, H200, B200, B300 and A100 PCIe were measured with benchmark version 4 of `mamf-finder.py` (the report header prints it), and MI300X with an earlier version that defined both headlines differently, so compare it with the rest only roughly.
- MI325X was measured on 2026-10-05 with the unchanged version 4 finder at [`30ddd970`](https://github.com/stas00/ml-engineering/commit/30ddd97054eb01035c0a5079a58f011df603b525), with siblings idle. These are best-MAMF single-run pairs, not repeat medians or full-node results. FP8 input and output use the listed vendor format. See the [measurement details](https://github.com/stas00/ml-engineering/pull/140) for repeat ranges and higher MSMF results from separate runs.
- AMD MI250X has 2 GCDs - so the theoretical TFLOPS needs to be halved, as a single matmul uses only 1 of them and 383TFLOPS is reported for 2 GCDs.

**Why MSMF is well below Theory (and why that is not a broken GPU):** the advertised peak assumes the Tensor Cores run at their *Tensor Core clock* the whole time (B200 1856 MHz → 2250 bf16 TFLOPS, see the [clock table](#clock-speed)). The bf16 MSMF runs in this table ran near their GPUs' power limits (B200 1000 W, B300 1100 W, H200 700 W), and what that does to the clock differs by GPU:

- **B200:** NVML, the library `nvidia-smi` reads the clock from, reports 1399–1443 MHz, against 1856 MHz, and that reading runs [high](../../training/performance/README.md#measuring-tfu): in one run on GPU 0 of a B200 node, with its siblings idle, NVML reported 1433 MHz for an MSMF of 1463 at 3072×18944×4608, while Nsight Systems counted 1292 MHz inside the matmul kernel. With the counted clock the ceiling is `2250 × 1292/1856 ≈ 1566`, of which 1463 is 93%: the clock explains about 30 of the 35 points by which this run falls short of Theory (65.0%).
- **B300:** NVML reports 1383–1445 MHz. Sustained, that was within 2% of the counted clock (1342 against 1340 MHz at the same shape, 1409 against 1385 MHz at 2560×18944×3584); in the short burst it read 17–20% high (2032 MHz reported, 1692–1730 MHz counted).
- **H200:** at its MSMF shape (1536×2816×6144, much smaller than B200's) NVML reports 1860–1918 MHz, above the 1830 MHz Tensor Core clock. If that reads about 12% high, as an H200's did at the power limit in [Measuring TFU](../../training/performance/README.md#measuring-tfu), the counted clock would be about 1665–1720 MHz, and the clock would explain only about 6–9 of the 24 points by which H200's MSMF falls short of Theory (76.3%); most of the gap would come from something else.

**Why MAMF is usually above MSMF:** MAMF is measured in a short burst after an idle gap, MSMF once the GPU is saturated.

- The two often land on *different* shapes. On GPU 0 of a B300 node, `6656×9472×4096` bursts at a reported **2032 MHz / 281 W → 1962 TFLOPS** (MAMF) but holds 1526 TFLOPS once saturated; `2560×18944×3584` bursts at only 1905 TFLOPS, at the same reported 2032 MHz, yet holds **1445 MHz / 1071 W → 1541 TFLOPS** (MSMF).
- `mamf-finder.py` times queued bursts after an idle and reports the median of the 5 fastest iterations whose sampled clock reached boost; if no candidate reaches it, the finder falls back to the fastest candidate and warns that its MAMF is a base/throttled-clock reading. The sampled clock is the reported one, which reads high in a burst (see the B300 bullet above). It also prints each winning shape in both regimes.
- AMD MI300X has no such burst: it reaches its 750 W cap within the first ~4 ms kernel, so its MAMF is only 3-4% above MSMF and is a noisy reading of the same throttled state - use MSMF.

Also it's important to understand that knowing the Maximum Achievable Matmul TFLOPS at some particular shape like `4352x3840x13568` doesn't mean you can expect to get the same performance in your real application because chances are low that you will ever hit that exact shape. Instead, to know your system well, you'd run the [MAMF Finder](benchmarks/README.md#maximum-achievable-and-sustainable-matmul-flops-finder) with the actual shapes your model is using during its training. This really is the main intention of this tool. You will have a good sense of when you can stop optimizing by comparing the TFLOPS reported by your training to Maximum Achievable MatMul TFLOPS you measured on your specific accelerator cluster.

And to conclude this section I'd like to repeat again that **the intention here is not to point fingers at which accelerator is less efficient than another, but to give a sense of what's what and how to navigate those theoretical specs and to help you understand when you need to continue optimizing your system and when to stop. So begin with these notes and numbers as a starting point, then measure your own use case and use that latter measurement to gain the best outcome.**

update: this new metric is starting to catch on. AMD published this graph and [explanations of why the efficiency of accelerators is going down as they get faster](https://rocm.blogs.amd.com/software-tools-optimization/Understanding_Peak_and_Max-Achievable_FLOPS/README.html):

![maf-nvidia-amd-efficiency.png](images/maf-nvidia-amd-efficiency.png)

[source](https://rocm.blogs.amd.com/software-tools-optimization/Understanding_Peak_and_Max-Achievable_FLOPS/README.html)


#### Not all accelerators are created equal

While measuring how well an accelerator performs, you need to be aware that while it gives you the ballpark performance numbers, other accelerators are likely to perform slightly differently. I have seen 5% and higher differences on an 8-GPU node.

This partially has to do with manufacturing processes, how well each accelerator is installed and much more about how equally each accelerator is cooled. For example, when air cooling is used it's very likely that the accelerators closer to the source of cooling will perform better than those further away, especially since now the hot air dissipated from one row gets blown into the next row of accelerators. Things should be better with liquid cooling.

##### Silicon lottery

Even two chips coming off the same wafer are not identical. Tiny variations during manufacturing mean each die ends up with slightly different transistor characteristics. Some leak more current, some need higher voltage to switch reliably at a given frequency, others can run cooler or hotter at the same workload. This is known as the **silicon lottery**: you can buy two GPUs with the same model number and SKU and get measurably different performance and power behavior from them.

The way this is characterized is the per-chip **V-F-T curve** (Voltage-Frequency-Temperature). Every die has its own surface describing the minimum voltage required to run stably at a given frequency and temperature. A "good" die can hit higher frequencies at lower voltage (less heat, less power, more headroom before throttling); a "weaker" die needs more voltage for the same clock, which produces more heat, which then forces the clock down sooner under load. So the curves are not parallel. Two dies that are equal at idle can diverge significantly once they're hot and under sustained compute.

In data-center accelerators the boost-clock and TDP spec is set conservatively so that every binned chip can meet it, but the *actual sustained performance* still falls anywhere on a distribution. Combined with uneven cooling (see above), this explains why on the same 8-GPU node you can see 5%+ MAMF spread between GPUs even when all of them pass the same factory binning.

Therefore, you want to measure the performance of all accelerators on the node and do it at the same time. For example, on NVIDIA nodes, if each benchmark measures a single accelerator, you could do:
```bash
CUDA_VISIBLE_DEVICES=0 ./some-benchmark &
CUDA_VISIBLE_DEVICES=1 ./some-benchmark &
...
CUDA_VISIBLE_DEVICES=7 ./some-benchmark &
wait
```

Now here what you want is the slowest performance as when used in an ensemble that slowest accelerator (straggler) will set the speed for all other accelerators.

A straggler doesn't have to fail any test to slow the whole job down - [How one straggler was found](benchmarks/README.md#how-one-straggler-was-found) walks through finding one on 4 8x B200 nodes, which a matmul benchmark and DCGM both passed.

If you do multi-node training then, of course, you'd want to measure them all.

So if you decide to calculate your achievable [MFU](../../training/performance/README.md#mfu-vs-hfu) (rather than theoretical one) you'd want to measure the achievable FLOPS across all participating accelerators and pick the value of the slowest accelerator. (If it really is an outlier you might want to consider replacing it as well).

##### A measured example

On one 8x B200 node, measured with [`mamf-finder-all-gpus.py`](benchmarks/mamf-finder-all-gpus.py) while all 8 GPUs computed at once, the GPUs' MAMF ranged from 1693 to 1766 TFLOPS, 4.3% apart, and their [MSMF](#maximum-achievable-and-sustainable-matmul-flops-comparison-table) from 1421 to 1460, 2.7% apart. This isn't measurement noise: over 5 rounds of the same measurement each GPU stayed in its own part of the range (GPU0 averaged an MSMF of 1417 TFLOPS, GPU5 1472), while any one GPU moved by at most 1.7% from round to round. An 8x H200 node showed the same picture, with MSMF 2.7% apart.

In synchronous training every step waits for the slowest GPU, so this node trains at 1421 TFLOPS, not at the 1439 of its median GPU, and a multi-node job runs at the slowest GPU among all its nodes. One GPU that is 5% slower than the rest makes the compute of a 1,024-GPU job about 5% slower - as if about 50 of its GPUs sat idle.

So know your slowest GPU, and replace one that stays well below its node's median. A few percent is the normal silicon lottery, and every node has a slowest GPU: here GPU0 is 1.3% below the median, which is no reason to replace it. A GPU that stays further below - the [evaluate-cluster skill](../../skills/evaluate-cluster/SKILL.md) flags one that is more than 5% below its node's median in three passes in a row - is worth checking for a cooling problem first, and if the gap remains, asking your provider to replace it.




### Accelerator memory size and speed

The accelerators use [High Bandwidth Memory](https://en.wikipedia.org/wiki/High_Bandwidth_Memory) (HBM) which is a 3D version of SDRAM memory. For example, the 80GiB A100-SXM comes with HBM2e at 2.0TBps, and the 80GiB H100-SXM comes with HBM3 at 3.35TBps (see the full table per accelerator below).

Here are the specs:

| Type  | Max data<br> rate speed per<br> pin (Gbps) | Stack<br> Height | Bits per<br> Channel | Number<br> of dies<br> per stack | Die capacity<br> per stack<br> (GiBs) | Max capacity<br> per stack<br> (GiBs) | Max data<br> rate per<br> stack (GBps) |
| :---- | -----------------------------------------: | ---------------: | -------------------: | -------------------------------: | ------------------------------------: | ------------------------------------: | -------------------------------------: |
| HBM1  |                                        1.0 |                8 |                  128 |                                4 |                                     1 |                                     4 |                                    128 |
| HBM2  |                                        2.4 |                8 |                  128 |                                8 |                                     1 |                                     8 |                                    307 |
| HBM2e |                                        3.6 |                8 |                  128 |                               12 |                                     2 |                                    24 |                                    461 |
| HBM3  |                                        6.4 |               16 |                   64 |                               12 |                                     2 |                                    24 |                                    819 |
| HBM3e |                                        9.6 |               16 |                   64 |                               16 |                                     3 |                                    48 |                                   1229 |
| HBM4  |                                        8.0 |               32 |                   64 |                               16 |                                     4 |                                    64 |                                   2048 |

Notes:

- While I was researching this table I found a wide variation of the above numbers. I think it's because either there were different implementations or the specs changed several times and different publications caught different specs. The table above comes from [wikipedia](https://en.wikipedia.org/wiki/High_Bandwidth_Memory).
- Since HBM is a stack of multiple DRAM chips, the *Stack Height* specifies how many chips are per device.

Beware that sometimes memory specs may not be very clear about what GB means. Sometimes it's GiB (`2**30` bytes), but written as GB. At other times it's actually GB (`10**9` bytes). Bandwidth (`GBps`, `TBps`) almost always means decimal units (`1GBps = 10**9` bytes per second). To convert GiB to GB: `x * 2**30 / 10**9`. To convert from GB to GiB: `x * 10**9 / 2**30`. Most often, memory size will be in GiB (with the `i` omitted), while bandwidth will use decimal GBps or TBps.

To make things even more confusing, the advertised capacity isn't always what you actually get to use. NVIDIA quotes 192GB for a Blackwell GPU ([Inside NVIDIA Blackwell Ultra](https://developer.nvidia.com/blog/inside-nvidia-blackwell-ultra-the-chip-powering-the-ai-factory-era/), Table 2) but 180GB per GPU for HGX B200, 1.44TB for 8 ([HGX reference architecture](https://docs.nvidia.com/reference-architectures/hgx-ai-factory-h100-h200-b200/components)). One possible explanation is that a B200 physically has 192GiB of HBM3e - 8 stacks of 24GiB each (these are GiB and not decimal GB: DRAM die density is inherently binary, so a stack of 8x 24Gbit dies is `8*24*2**30/8 = 24GiB`, and 8 stacks give 192GiB - vendors just print it as "192GB"). Under this interpretation, only about 180GiB is usable in HGX/DGX systems: `192*15/16 = 180` exactly, suggesting that 1/16 is held back or disabled. So the 192-versus-180 difference would be physical versus usable capacity, not GB versus GiB, and this is why the table below lists NVIDIA's 180GB hardware/platform figure.

However, these B200 figures - the 192GiB physical capacity, the eight-stack layout, the binary units and the 1/16 - are inferred from arithmetic; NVIDIA hasn't documented them:

- The NVIDIA Management Library (NVML) reports a 7680-bit memory bus on both B200 and B300, 15/16 of the 8192 bits that eight full 1024-bit HBM3e stacks would give; the matching fraction doesn't establish a common cause or the physical stack count.
- B300's 288GB and 270GB figures have the same 15/16 ratio (`288*15/16 = 270`), but even its layout isn't settled: NVIDIA's [Inside NVIDIA Blackwell Ultra](https://developer.nvidia.com/blog/inside-nvidia-blackwell-ultra-the-chip-powering-the-ai-factory-era/) lists its HBM as "Eight 12-Hi stacks", while the same post's correction note says it was updated "to show the proper 12 HBM stacks instead of 8".
- If GB200 and GB300 also have 192 and 288GiB physical, their 186 and 279GB per GPU would mean 1/32 held back, not 1/16, so the share isn't the same on every system.

What the GPUs report:

- torch: 182631MiB on a B200 (torch labels it MB), 178.4GiB or 191.5GB, and 274113MiB on a B300, 267.7GiB or 287.4GB.
- `nvidia-smi`: 183359MiB on a B200, 179.1GiB or 192.3GB, and 275040MiB on a B300, 268.6GiB or 288.4GB.

Both readings are more than 180 and 270 decimal GB, so NVIDIA's usable figures aren't decimal GB, and `nvidia-smi`'s are more than 192 and 288 decimal GB, so the physical capacity isn't exactly 192 or 288 decimal GB either. Neither shows how much memory is physically there.

Typically, the more on-device memory an accelerator has, the better its performance. At any given time usually most of the model weights aren't being used as they wait for their turn to be processed and thus large memory allows more of the model to be on the accelerator memory and immediately available for access and update. When there is not enough memory, sometimes the model has to be split across multiple accelerators, or offloaded to CPU and/or disk.

Here are the memory specs for the recent high end accelerators (some aren't GA yet), sorted by memory size, then bandwidth:

**Generally available:**

| Accelerator           | Memory<br>(GB) | Type  | Peak<br>Bandwidth<br>(TBps) |
| :-------------------- | -------------: | :---- | --------------------------: |
| NVIDIA Rubin SXM      |            288 | HBM4  |                       19.20 |
| AMD MI355X            |            288 | HBM3e |                        8.00 |
| AMD MI350X            |            288 | HBM3e |                        8.00 |
| NVIDIA GB300 SXM      |            279 | HBM3e |                        8.00 |
| NVIDIA B300 SXM       |            270 | HBM3e |                        7.70 |
| AMD MI325X            |            256 | HBM3e |                        6.00 |
| NVIDIA Rubin HGX      |            252 | HBM4  |                       16.00 |
| Google TPU v7x        |            192 | ?     |                        7.38 |
| AMD MI300X            |            192 | HBM3  |                        5.30 |
| NVIDIA GB200 SXM      |            186 | HBM3e |                        8.00 |
| NVIDIA B200 SXM       |            180 | HBM3e |                        7.70 |
| AWS Trainium3         |            144 | HBM3e |                        4.90 |
| NVIDIA GH200 SXM (2)  |            144 | HBM3e |                        4.90 |
| NVIDIA H200 SXM       |            141 | HBM3e |                        4.80 |
| NVIDIA H200 NVL       |            141 | HBM3e |                        4.80 |
| Intel Gaudi3          |            128 | HBM2e |                        3.70 |
| AMD MI250             |            128 | HBM2e |                        3.28 |
| AMD MI250X            |            128 | HBM2e |                        3.28 |
| NVIDIA GH200 SXM (1)  |             96 | HBM3  |                        4.00 |
| AWS Trainium2 / Ultra |             96 | HBM3  |                        2.90 |
| Intel Gaudi2          |             96 | HBM2e |                        2.46 |
| Google TPU v5p        |             95 | HBM2e |                        2.76 |
| NVIDIA H100 SXM       |             80 | HBM3  |                        3.35 |
| NVIDIA A100 SXM       |             80 | HBM2e |                        2.00 |
| NVIDIA H100 PCIe      |             80 | HBM3  |                        2.00 |
| NVIDIA A100 PCIe      |             80 | HBM2e |                        1.94 |
| NVIDIA L40S           |             48 | GDDR6 |                        0.86 |
| Google TPU v6e        |             32 | ?     |                        1.64 |
| Google TPU v4         |             32 | HBM2  |                        1.20 |
| Google TPU v5e        |             16 | HBM2  |                        0.82 |

NVIDIA's B200, B300, GB200 and GB300 rows are its per-GPU platform figures, which the 192-versus-180 explanation above suggests are net of reserved memory. The TPU v5p row is net too: Google lists 95GiB usable out of 96GiB physical. The TPU v7x and v6e rows are physical: Google lists them that way, and v6e has 31.25GiB usable. The other rows are the vendors' headline capacities.

**Announced, availability not confirmed:**

| Accelerator           | Memory<br>(GB) | Type    | Peak<br>Bandwidth<br>(TBps) |
| :-------------------- | -------------: | :------ | --------------------------: |
| Intel GPU D270        |            480 | LPDDR5X |                        1.50 |
| AMD MI455X            |            432 | HBM4    |                       23.30 |
| Huawei Ascend 950DT   |             96 | ?       |                        4.00 |


Notes:

* Intel GPU D270 (Crescent Island) is the memory-capacity outlier here: it uses LPDDR5X rather than HBM, trading bandwidth for capacity and cost. The `480` is the maximum ODM configuration; Intel's own reference PCIe card ships with `160GB`. The `1.5TBps` comes from a 1280-bit bus running LPDDR5X at 9.6Gbps - high for LPDDR, but well below the HBM parts above. See [note 30 in the TFLOPS table](#tflops-comparison-table) for sources.

* The listed sizes preserve vendor-published `GB` labels. As of 2026-07-29, NVIDIA's [HGX AI Factory components](https://docs.nvidia.com/enterprise-reference-architectures/hgx-ai-factory/latest/components.html) page lists B200 at 180GB, and its [MIG table](https://www.nvidia.com/en-gb/technologies/multi-instance-gpu/) lists B200 at 180GB and GB200 at 186GB. NVIDIA's [OpenFold2 support matrix](https://docs.nvidia.com/nim/bionemo/openfold2/2.0.0/support-matrix.html) instead lists B200 at 192GB without explaining whether the discrepancy reflects physical, usable, reserved, or differently reported capacity. This table follows the hardware and platform values; the possible physical-capacity explanation above is inferred from arithmetic, not a documented NVIDIA specification.

* The `NVIDIA Rubin SXM` row is the standard Rubin GPU (the `288`GB HBM4 part, sometimes called `R200`). `19.20 TBps` is NVIDIA's current per-GPU figure on the [Vera Rubin NVL72](https://www.nvidia.com/en-us/data-center/vera-rubin-nvl72/) spec page - `288 GB HBM4 | 19.2 TB/s` in the single-GPU column - cut from an earlier `22` target. Rubin CPX (a separate monolithic prefill GPU; NVIDIA officially lists only `128GB GDDR7` and `30` PFLOPS NVFP4, no per-GPU bandwidth) and the later Rubin Ultra (HBM4e) are distinct parts with their own memory, not covered by this row.

* The `NVIDIA Rubin HGX` row is the Rubin GPU of 8-GPU HGX Rubin NVL8 nodes: AWS's [P7-Rubin](https://aws.amazon.com/ec2/instance-types/p7/) gives 252GB at up to 16TBps per GPU. NVIDIA's [HGX page](https://www.nvidia.com/en-us/data-center/hgx/) agrees in its node totals, 2TB and 130TBps for 8 GPUs, though its per-GPU line gives 288GB at 22TBps.

* `AWS Trainium3` is from the [Trainium3 architecture documentation](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/platforms/arch/neuron-hardware/trainium3.html). `Google TPU v7x` and `Google TPU v6e` are from the [TPU7x](https://docs.cloud.google.com/tpu/docs/tpu7x) and [v6e](https://docs.cloud.google.com/tpu/docs/v6e) documentation, which don't name the HBM generation, hence `?`.

* I didn't include `NVIDIA H100 dual NVL` as it's 2x H100 GPUs with 14GiB memory extra per chip and slightly faster memory (3.9TBps vs 3.35TBps) - but it would have an unfair advantage in the above table as everything else is per-chip. (I guess AMD250 is also 2 GCDs, but they aren't very competitive anyway and will soon be displaced from this table by newer offerings)

#### How to calculate theoretical memory bandwidth

The `Peak Bandwidth` figures above aren't measured. Like the [theoretical TFLOPS](#how-to-calculate-theoretical-tflops), they're calculated from three numbers:

```
bandwidth (bytes/sec) = memory clock (Hz) * bus width (bytes) * 2
```

The `*2` is because HBM, like all Double Data Rate memory, transfers on both the rising and the falling clock edge - hence one transfer per half-cycle rather than per cycle. The bus width is the *whole* memory interface summed across every stack, not one stack's width, which is the easiest of the three to get wrong.

Worked on a B200: `nvidia-smi -q -d CLOCK` reports a 3996MHz maximum memory clock and NVML a 7680-bit bus, so 960 bytes:

- `3996*10**6 * 960 * 2 / 10**12 = 7.67` TBps

against the 7.70TBps NVIDIA publishes and this table carries. This is a *cross-check* rather than a way to obtain the number: if your result is far off rather than a percent or so off, the clock or the bus width is wrong. The bus width is the likelier one: eight full 1024-bit stacks would make 8192 bits and 8.18TBps, but a B200 reports 7680, 15/16 of that.

Both measured inputs are readable from the accelerator itself, so nothing has to be transcribed from a spec sheet:

```python
import torch
p = torch.cuda.get_device_properties(0)
# memory_clock_rate is the *peak* clock in kHz; memory_bus_width is in bits
bw = p.memory_clock_rate * 1e3 * (p.memory_bus_width / 8) * 2 / 1e12
print(f"{p.name}: {p.memory_clock_rate/1e6:.3f}GHz x {p.memory_bus_width}-bit bus -> {bw:.2f}TBps")
```

PyTorch 2.14 has `memory_clock_rate` (the peak memory clock, in kHz) and `memory_bus_width` (in bits); 2.9.1 doesn't. On an older PyTorch, NVML gives the same two numbers through `pynvml`: `nvmlDeviceGetMaxClockInfo(handle, NVML_CLOCK_MEM)` in MHz and `nvmlDeviceGetMemoryBusWidth(handle)` in bits.

Blackwell's per-GPU memory specs in 8-GPU HGX servers (B200, B300) and Grace Blackwell systems (GB200, GB300):

| Accelerator      | Memory<br>(GB) | Bus width<br>(bits) | Published<br>(TBps) | Theoretical<br>(TBps) |
| :--------------- | -------------: | ------------------: | ------------------: | --------------------: |
| NVIDIA B200 SXM  |            180 |                7680 |                 7.7 |                  7.67 |
| NVIDIA B300 SXM  |            270 |                7680 |                 7.7 |                  7.67 |
| NVIDIA GB200 SXM |            186 |                7936 |                 8.0 |                  7.93 |
| NVIDIA GB300 SXM |            279 |                7936 |                 8.0 |                  7.93 |

- All four have a 3996MHz peak memory clock.
- 7680 bits is 30/32 of the 8192 bits that eight full stacks would give (the 15/16 above), and 7936 bits is 31/32. NVIDIA's capacities split the same way: 180 and 270GB are 30/32 of the 192 and 288GB it gives as the maximum, 186 and 279GB are 31/32.
- Sources: bus widths from [Dissecting NVIDIA Blackwell](https://arxiv.org/abs/2612.19167) (Table 1), NVIDIA's [nvCOMP benchmark systems table](https://github.com/NVIDIA/CUDALibrarySamples/blob/5187533a04a9/nvCOMP/benchmarks/results/nvcomp_v6.1_perf/nvcomp_v6.1_perf_Systems.csv) and, for B200 and B300, NVML; clocks and theoretical bandwidths from OpenXLA's device specs ([B200](https://github.com/openxla/xla/blob/a52c5db8f927/xla/backends/gpu/target_config/specs/b200.txtpb), [B300](https://github.com/openxla/xla/blob/a52c5db8f927/xla/backends/gpu/target_config/specs/b300.txtpb), [GB200](https://github.com/openxla/xla/blob/a52c5db8f927/xla/backends/gpu/target_config/specs/gb200.txtpb), [GB300](https://github.com/openxla/xla/blob/a52c5db8f927/xla/backends/gpu/target_config/specs/gb300.txtpb)); memory and published bandwidth from NVIDIA's [Blackwell](https://dam-cdn.nvd.orangelogic.com/AssetLink/y441155802qub41q118b2852i557jem5.pdf) and [Blackwell Ultra](https://dam-cdn.nvd.orangelogic.com/AssetLink/1k0p832eq8r5ca0u5383ie5o4tp3bst1.pdf) datasheets.

Two things to watch:

- Use the **peak** memory clock: `Max Clocks` in `nvidia-smi -q -d CLOCK`, or PyTorch's `memory_clock_rate`, rather than the current reading, which can be lower.
- This is the *theoretical* ceiling; what a real workload achieves is lower - see [Measuring achievable memory bandwidth](#measuring-achievable-memory-bandwidth) below, and [Do more SMs give more TFLOPS?](../../training/performance/README.md#do-more-sms-give-more-tflops) for why aggregate peaks and achieved throughput diverge in general.

Memory speed (bandwidth) is, of course, very important since if it's not fast enough, the compute ends up idling waiting for the data to be moved to and from the memory.

#### Measuring achievable memory bandwidth

The theoretical bandwidth is a ceiling, like theoretical TFLOPS (see [Maximum Achievable and Sustainable FLOPS](#maximum-achievable-and-sustainable-flops)). To see what the memory actually delivers, time a copy of a buffer from one place in the accelerator's memory to another. The buffer has to be much larger than the L2 cache, so that the cache can't serve the reads in place of the HBM. A copy reads every byte once and writes it once, so the copy tests below count twice the buffer's size; a read-only test counts it once.

On NVIDIA, a copy can run on the copy engines, the GPU's dedicated data-movement units that work apart from the SMs, or as a kernel on the SMs. [NVIDIA/nvbandwidth](https://github.com/NVIDIA/nvbandwidth) measures both on every GPU of the node, built as shown in [nvbandwidth](../../network/benchmarks/README.md#nvbandwidth):

```bash
./nvbandwidth -t device_local_copy     # copy, on the copy engines
./nvbandwidth -t device_local_read_sm  # read only, on the SMs
```

Each test prints one number per GPU in GB/s (10^9 bytes per second), using a 512MiB buffer by default; the copy-engine copy gave the same results with `-b 4096` (4GiB).

The same copy in PyTorch needs 8GiB free for its two 4GiB buffers, plus CUDA's own overhead:

```python
import statistics
import torch
n = 4 * 2**30  # 4GiB, far larger than any L2 cache
src = torch.randint(0, 255, (n,), dtype=torch.uint8, device="cuda")
dst = torch.empty_like(src)
for _ in range(5):  # warmup
    dst.copy_(src)
start = torch.cuda.Event(enable_timing=True)
end = torch.cuda.Event(enable_timing=True)
times = []
for _ in range(20):
    start.record(); dst.copy_(src); end.record(); end.synchronize()
    times.append(start.elapsed_time(end) / 1e3)
tbps = 2 * n / statistics.median(times) / 1e12  # read + write
print(f"{tbps:.2f}TBps")
```

PyTorch runs this copy as a `cudaMemcpyAsync`, and its results matched nvbandwidth's copy-engine copy within 1%.

[STREAM](https://www.cs.virginia.edu/stream/) is the classic memory bandwidth benchmark for CPUs, and [BabelStream](https://github.com/UoB-HPC/BabelStream) implements its kernels for GPUs. The figure usually quoted is Triad, `a[i] = b[i] + q * c[i]` for a scalar `q`: it reads two arrays and writes one, so it counts three times the array size. BabelStream's CUDA code comes in two variants. For Triad, `cuda` gives each thread one element, and `cuda-tuned` has each thread load 4 elements of each input before computing:

```bash
git clone https://github.com/UoB-HPC/BabelStream && cd BabelStream
cmake -B build -DMODEL=cuda-tuned -DCUDA_ARCH=sm_100 -DCMAKE_CUDA_COMPILER=$(which nvcc)  # sm_90 H200, sm_100 B200, sm_103 B300
cmake --build build
./build/cuda-tuned-stream --float --arraysize $((2**30)) --terabytes
```

`--float --arraysize $((2**30))` gives three 4GiB fp32 arrays (the default is fp64). For the stock variant, use `-B build-cuda -DMODEL=cuda` and run `./build-cuda/cuda-stream`. BabelStream prints its fastest run; the table gives the median run, up to 0.4% lower.

The results per GPU, with BabelStream's Triad in both variants:

| Accelerator     | Published<br>(TBps) | Theoretical<br>(TBps) | Read only<br>(TBps) | Copy,<br>nvbandwidth<br>(TBps) | Copy,<br>PyTorch<br>(TBps) | nvbandwidth copy /<br>theoretical | Triad,<br>`cuda`<br>(TBps) | Triad,<br>`cuda-tuned`<br>(TBps) |
| :-------------- | ------------------: | --------------------: | ------------------: | -----------------------------: | -------------------------: | --------------------------------: | -------------------------: | -------------------------------: |
| NVIDIA H200 SXM |                 4.8 |                  4.81 |                4.71 |                           4.24 |                       4.25 |                               88% |                       2.98 |                             4.38 |
| NVIDIA B200 SXM |                 7.7 |                  7.67 |                7.49 |                           6.66 |                       6.62 |                               87% |                          – |                                – |
| NVIDIA B300 SXM |                 7.7 |                  7.67 |                7.36 |                           6.61 |                       6.57 |                               86% |                       3.60 |                             7.08 |

- Published: NVIDIA's [H200 page](https://www.nvidia.com/en-us/data-center/h200/) and the [Blackwell technical brief](https://resources.nvidia.com/en-us-blackwell-architecture) (Table 3). NVIDIA's [Inside NVIDIA Blackwell Ultra](https://developer.nvidia.com/blog/inside-nvidia-blackwell-ultra-the-chip-powering-the-ai-factory-era/) (Table 2) lists a maximum of 8 for Blackwell and Blackwell Ultra without naming a system: the [GB200 and GB300 figure](#how-to-calculate-theoretical-memory-bandwidth), and close to the 8.18 of a full 8192-bit bus.
- H200: an 8-GPU node at a 700W power limit, torch 2.9.1. B200: an 8-GPU node at 1000W, torch 2.9.1. B300 SXM6 AC at 1100W, torch 2.14.0: nvbandwidth and PyTorch on 2 GPUs, BabelStream on 8. With PyTorch's copy and BabelStream's Triad, each GPU alone and all GPUs at once agreed within 0.3%.
- B200's Triad isn't shown: its memory is the same as B300's.

The theoretical figures come from [the formula above](#how-to-calculate-theoretical-memory-bandwidth), with the memory clock and bus width NVML reports. The B200 and the B300 both run at 3996MHz on a 7680-bit bus, as in the worked example above. The H200 runs at 3201MHz on a 6016-bit bus, not the 6144 bits of six full 1024-bit stacks: `3201*10**6 * 752 * 2 / 10**12 = 4.814`.

In these runs, reading alone came within about 2-4% of the theoretical figure, and a copy-engine copy about 10 percentage points below reading alone. To judge a memory-bound kernel, compare it with the measured figure for its access pattern rather than with the spec.

On B300, the tuned kernel gets about twice the stock kernel's Triad bandwidth from the same operation.

Triad in bf16, as PyTorch runs it: `alpha` does the multiply inside `torch.add`, so no temporary `q * c` is written and read back:

```python
import statistics
import torch
n = 2 * 2**30  # 4GiB of bf16 per tensor, 12GiB for all three
b = torch.rand(n, dtype=torch.bfloat16, device="cuda")
c = torch.rand_like(b)
a = torch.empty_like(b)
q = 0.4
for _ in range(5):  # warmup
    torch.add(b, c, alpha=q, out=a)
start = torch.cuda.Event(enable_timing=True)
end = torch.cuda.Event(enable_timing=True)
times = []
for _ in range(100):
    start.record(); torch.add(b, c, alpha=q, out=a); end.record(); end.synchronize()
    times.append(start.elapsed_time(end) / 1e3)
tbps = 3 * a.nbytes / statistics.median(times) / 1e12  # 2 reads + 1 write
print(f"{tbps:.2f}TBps")
```

| Accelerator     | Triad, bf16,<br>PyTorch<br>(TBps) |
| :-------------- | --------------------------------: |
| NVIDIA H200 SXM |                              4.38 |
| NVIDIA B300 SXM |                              7.02 |

PyTorch's bf16 Triad comes within 1% of BabelStream's `cuda-tuned` fp32 Triad.

#### Locality domains: GPUs made of two dies

Starting with Blackwell, NVIDIA's data center GPUs are two compute dies in one package, which CUDA calls locality domains: B200, B300 and GB300 have two, and so does Rubin. Hopper (H100, H200) and earlier GPUs are a single die and report one domain, so this section doesn't apply to them. Each die has half the HBM; on B200 and B300 CUDA guarantees each die 70 SMs, 140 of the 148, and the default split below leaves the other 8 out. By default, CUDA's allocator, `cudaMalloc`, stripes memory across both dies, so a kernel on one die reads about half its data from the other. That is how ordinary code gets both dies' bandwidth.

CUDA 13.4 added an [API](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/locality-domains.html) that lets a program keep a die's work on that die:

- **Memory:** a memory pool whose location is one domain; `cudaMalloc` has no domain argument.
- **SMs:** a [green context](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/green-contexts.html) made of one domain's SMs; kernels launched on its streams run only there.

```cpp
int dev = 0, d = 0, n = 0;  // die d
cudaDeviceGetAttribute(&n, cudaDevAttrLocalityDomainCount, dev);
if (n != 2) return;  // 1 under MIG, vGPU, NUMA mode or Windows
cudaDevResource all, die[2], rest;
cudaDeviceGetDevResource(dev, &all, cudaDevResourceTypeSm);
cudaDevSmResourceGroupParams p[2] = {};
for (int i = 0; i < 2; i++) {
    p[i].flags = cudaDevSmResourceGroupLocalityDomainId;
    p[i].localityDomainId = i;
}
// rest: the 8 SMs the split leaves out
cudaDevSmResourceSplit(die, 2, &all, &rest, 0, p);
cudaDevResourceDesc_t desc;
cudaDevResourceGenerateDesc(&desc, &die[d], 1);
cudaExecutionContext_t ctx;
cudaGreenCtxCreate(&ctx, desc, dev, 0);
cudaStream_t s;
cudaExecutionCtxStreamCreate(&s, ctx, cudaStreamNonBlocking, 0);

cudaMemPoolProps pp = {};
pp.allocType = cudaMemAllocationTypePinned;
pp.location.type = cudaMemLocationTypeDeviceLocalityDomain;
pp.location.localized.deviceId = dev;
pp.location.localized.localityDomainId = d;
cudaMemPool_t pool;
cudaMemPoolCreate(&pool, &pp);
void *buf;
// 1GiB on die d; kernels launched on s run on die d's SMs
cudaMallocFromPoolAsync(&buf, size_t(1) << 30, pool, s);
```

- The API needs a 13.4 or newer user-mode driver (`libcuda`). On an older driver branch that NVIDIA's [forward compatibility table](https://docs.nvidia.com/deploy/cuda-compatibility/forward-compatibility.html) lists for CUDA 13.4, e.g. R580, the toolkit's `cuda-compat` package, unpacked without root, provides that `libcuda`: put its libraries first on `LD_LIBRARY_PATH`.
- PyTorch exposes the API in beta, with `cuda-bindings` 13.4 or newer: `torch.cuda.green_contexts.GreenContext.split(locality_domain_ids=...)` since 2.15, `torch.cuda.LocalizedAllocator` since 2.16.
- vLLM uses it only on Rubin so far, for NVFP4 mixture-of-experts (MoE) layers: `VLLM_USE_LOCALITY_DOMAINS=1`, with FlashInfer kernels that [reject other GPUs](https://github.com/flashinfer-ai/flashinfer/pull/5276).

What it is worth, measured on B300 SXM6 AC at its 1100W power limit, with CUDA 13.5, cuBLAS 13.11 and three programs in [benchmarks/locality-domains](benchmarks/locality-domains): [locality-bench.cu](benchmarks/locality-domains/locality-bench.cu) for latency and bandwidth, [locality-kernels-bench.cu](benchmarks/locality-domains/locality-kernels-bench.cu) for single kernels and [locality-decode-bench.cu](benchmarks/locality-domains/locality-decode-bench.cu) for a model's decode step (defined below). [locality-power.py](benchmarks/locality-domains/locality-power.py) reads their power from `nvidia-smi` samples. Each table gives the median over 32 GPUs.

Die 0's 70 SMs accessing memory striped across both dies, die 0's own memory, or die 1's; the % is against striped memory, + for better (lower latency, higher bandwidth):

| Metric           | Striped across both<br>(`cudaMalloc`) |      Same die |     Other die |
| :--------------- | ------------------------------------: | ------------: | ------------: |
| HBM latency (ns) |                                   408 |  312 (+23.5%) |  504 (-23.6%) |
| L2 latency (ns)  |                                   146 |   144 (+1.1%) |   147 (-1.0%) |
| Read (TBps)      |                                  5.20 | 3.63 (-30.3%) | 2.67 (-48.7%) |
| Write (TBps)     |                                  4.00 | 3.49 (-12.9%) | 2.46 (-38.5%) |

- Latency is a pointer chase: one thread follows a chain of dependent loads through random 128-byte lines, after the L2 cache is flushed (HBM) or once the chain sits in it (L2).
- A die working alone reads and writes faster on striped memory, which draws on both dies' HBM.
- [Characterizing CUDA Locality Domains on Blackwell GPUs](https://arxiv.org/abs/2611.07535) measured the same placements on B300, and also MoE GEMMs, inference attention and NCCL's collectives (communication between GPUs).

The whole GPU at once, against the default; + is better (higher bandwidth, lower power). This read kernel reaches 7.04TBps where nvbandwidth reaches 7.36TBps in the table above, so compare the layouts within this table:

| Metric          | Default:<br>148 SMs,<br>`cudaMalloc` | Each die's<br>70 SMs on<br>its own half | Each die's<br>70 SMs on<br>the other half | Each die's<br>70 SMs,<br>`cudaMalloc` |
| :-------------- | -----------------------------------: | --------------------------------------: | ----------------------------------------: | ------------------------------------: |
| Read (TBps)     |                                 7.04 |                            7.18 (+1.9%) |                             4.84 (-31.3%) |                          7.03 (-0.2%) |
| Read power (W)  |                                  760 |                            679 (+10.7%) |                               800 (-5.2%) |                           766 (-0.7%) |
| Write (TBps)    |                                 6.83 |                            6.90 (+1.0%) |                             4.76 (-30.4%) |                          6.76 (-1.1%) |
| Write power (W) |                                  830 |                            708 (+14.7%) |                               753 (+9.3%) |                           824 (+0.8%) |

Staying on the die takes 11-15% less power. Each die's 70 SMs on striped memory stay within 1% of the default's power, so the saving comes from locality, not from the 8 idle SMs. Modal, in an [article on Rubin](https://modal.com/blog/reprogramming-rubin), measured about 200W more for reading 4TBps from the other die instead of the local one, and DeepSeek's DeepGEMM [reports](https://github.com/deepseek-ai/DeepGEMM/pull/462) 100W less and a 5-10% higher clock for its die-local MoE kernels under heavy load.

Workloads split across the dies, each die working on data in its own memory, against the default, which runs one copy of the work on the whole GPU; + is better (higher throughput, lower power). Throughput and power are over 3 seconds of back-to-back runs.

bf16 GEMMs of 32Ki tokens with Llama-3.1-8B's four projection shapes, in TFLOPS. Split, each die computes half the output columns, either with a full copy of the input in its own memory, or with the input copied to the other die in every call:

| Projection       | Default | Split,<br>input on each die | Split,<br>input copied<br>every call |
| :--------------- | ------: | --------------------------: | -----------------------------------: |
| QKV              |    1419 |                1445 (+1.9%) |                         1340 (-5.6%) |
| Attention output |    1404 |                1410 (+0.4%) |                         1273 (-9.3%) |
| MLP up           |    1415 |                1427 (+0.8%) |                         1378 (-2.6%) |
| MLP down         |    1443 |                1430 (-0.9%) |                        1289 (-10.7%) |

Every GEMM runs at the power cap, split or not, so the split saves no power.

Memory-bound work. A decode step is the model's forward pass for the next token of each sequence in the batch, each sequence with a 32Ki-token KV cache (the keys and values of its earlier tokens). The step is the program's own, with random weights: cuBLAS calls and simple kernels, without the embedding lookup, rotary embedding or KV-cache append, and none of an inference engine's fused kernels. Split, each die holds half the attention heads, the feed-forward (MLP) layer, the KV cache and the output layer, and the dies add their partial results twice per layer:

| Workload                                           | Unit     | Default |          Split | Default<br>power (W) | Split<br>power (W) |
| :------------------------------------------------- | :------- | ------: | -------------: | -------------------: | -----------------: |
| Decode matrix-vector product, 8GiB of bf16 weights | GBps     |    6648 |   6796 (+2.2%) |                 1094 |       1051 (+3.9%) |
| fp32 AdamW optimizer update, 512Mi parameters      | GBps     |    6415 |   6435 (+0.3%) |                  982 |       830 (+15.5%) |
| Llama-3.1-8B decode step, batch 1                  | tokens/s |   158.0 |  162.6 (+2.9%) |                  643 |       556 (+13.5%) |
| Llama-3.1-8B decode step, batch 8                  | tokens/s |   816.2 |  868.3 (+6.4%) |                  871 |       762 (+12.5%) |
| Llama-3.1-8B decode step, batch 32                 | tokens/s |  1190.5 | 1216.8 (+2.2%) |                  965 |       817 (+15.3%) |
| Batch 8 as two replicas of batch 4, one per die    | tokens/s |   816.2 | 700.7 (-14.2%) |                  871 |       778 (+10.7%) |
| Batch 32 as two replicas of batch 16, one per die  | tokens/s |  1190.5 | 1125.7 (-5.4%) |                  965 |       822 (+14.8%) |

- The AdamW update and the decode steps run below the power cap, so the split saves power.
- The matrix-vector product runs at the cap only unsplit; split, it holds the top clock, 2032 against 1897MHz.
- Two replicas, one per die, are slower than one model at the same total batch, because each reads a full copy of the weights.

CUDA 13.5 can give the 8 left-out SMs to the dies (`cudaDevSmResourceGroupLocalityDomainSupplementalSms`). How many each die gets differs per GPU: 70+78 on 20 of the 32, 72+76 either way or 74+74 on the other 12. Work split evenly runs at the pace of the smaller die, so the split GEMMs gained mainly where it grew past 70, by a median 0.4-1.6%. AdamW and the matrix-vector product gained under 1%, the single-model decode steps barely changed, and the GEMM that copies its input in every call gained a median 1.5-4% on every GPU group.

In a PyTorch training program, none of FSDP2, DDP, DeepSpeed or Megatron-LM uses the API yet, so the memory placement and the per-die launches are done by hand with PyTorch 2.16's beta API:

```python
import torch
from torch.cuda.green_contexts import GreenContext, get_num_locality_domains

n = get_num_locality_domains(0)  # 2 on B200/B300
ctxs = GreenContext.split(locality_domain_ids=tuple(range(n)), device_id=0)
streams = [c.Stream() for c in ctxs]
pools = [torch.cuda.MemPool(allocator=torch.cuda.LocalizedAllocator(d, device="cuda:0").allocator())
         for d in range(n)]
with torch.cuda.use_mem_pool(pools[0], device="cuda:0"):
    x = torch.empty(1 << 28, device="cuda:0")  # in die 0's memory
# call fn(a[i], b[i]) on die i's stream; the current stream then waits for both
torch.cuda.execute_on_streams(streams, fn, a, b)
```

Most of a training step is matmuls, which ran at the power cap split or not in the GEMM table above; the optimizer update is memory-bound. Splitting only the update, measured with [locality-train-bench.py](benchmarks/locality-domains/locality-train-bench.py) on 4 nodes of 8 B300s, each node training on its own, in a synthetic training step (random tokens, a mean-square loss) of a Llama-3.1-8B-shaped model without its output layer, with [FSDP2 (ZeRO-3 mode)](../../training/model-parallelism/README.md#parallelism-network-collectives), bf16 compute, full [activation checkpointing](../../training/performance/README.md#gradient-checkpointing) and one 32Ki-token sequence per GPU:

- Both settings use PyTorch's foreach AdamW: by default one optimizer on the whole GPU; split, one per die, each updating half of the parameters on that die's stream, with their optimizer state in that die's memory pool.
- The parameters and gradients, which FSDP2 allocates, stay striped across both dies.
- The last two rows run the update alone, back to back for 10 seconds, on one step's gradients.
- Each time is the longest among the 8 GPUs in a step, then the median over the steps. Power and energy consumption come from NVML's energy counter. Each value is the median over the 4 nodes of the mean of two runs. The % is against the default, + is better (shorter time, lower power and energy consumption).

| Metric                                                        | Default |         Split |
| :------------------------------------------------------------ | ------: | ------------: |
| Training step (ms)                                            |    2875 |  2874 (+0.0%) |
| Optimizer update within the step (ms)                         |   11.96 | 11.69 (+2.2%) |
| Energy consumption of the 8 GPUs per step (J)                 |   24808 | 24807 (+0.0%) |
| Update alone: power per GPU (W)                               |    1019 |   921 (+9.6%) |
| Update alone: energy consumption of the 8 GPUs per update (J) |    95.0 | 84.8 (+10.7%) |

The update takes 0.4% of the step, so splitting it made no measurable difference to the step's time or energy consumption.


### Caches

High performance cache is used for storing frequently used instructions and data. L1 is usually the smallest and fastest, then L2 is a bit larger and a bit slower and there can be an L3 cache which is even bigger and slower. All these caches massively reduce trips to HBM.

The cache size is often important for when running benchmarks - as one needs to reset the cache between each experiment.

Cache specifications are difficult to normalize across vendors because they describe different resources and reporting scopes. For example, NVIDIA reports a combined and configurable L1/texture/shared-memory capacity per SM, AMD reports L1 per CU and L2 per XCD, and Intel Gaudi includes software-managed SRAM and configurable cache modes that don't map directly to a conventional GPU cache hierarchy.

Therefore the following tables preserve the scope used in the vendor documentation and don't derive per-accelerator totals by multiplying private local caches. Accelerators without a directly documented comparable value are omitted rather than filled with an estimate.

The first table compares the capacity of broadly shared on-chip caches. It is sorted by **Shared capacity** descending, then by **Approx. announced** descending. For a grouped row, the date is that of the newest product named in the row. This helps answer which accelerator publishes more broadly shared cache capacity, but it isn't a cache-performance ranking: cache type, bandwidth, latency, sharing domain, and workload hit rate still differ. Vendor unit labels are preserved, so the ordering of `MB` and `MiB` values is approximate.

| Shared capacity | Accelerator / architecture       | Cache type                     | Scope / qualification | Approx.<br>announced | Ref. |
| :-------------- | :------------------------------- | :----------------------------- | :-------------------- | :------------------- | :--- |
| 256MiB          | AMD MI350X / MI355X              | Infinity Cache (LLC)           | per accelerator       | 2025-06              | 1    |
| 256MiB          | AMD MI300X / MI325X              | Infinity Cache (LLC)           | per accelerator       | 2024-10              | 2    |
| 192MB           | AMD MI455X                       | global L2                      | per accelerator       | 2026-06              | 3    |
| 126MB           | NVIDIA Blackwell (GB200 example) | L2                             | per GPU               | 2024-03              | 4    |
| 96MiB           | Intel Gaudi3                     | configurable L3 or 4 L2 slices | per accelerator       | 2024-04              | 5    |
| 50MiB           | NVIDIA Hopper (H100 example)     | L2                             | per accelerator       | 2022-03              | 6    |
| 40MiB           | NVIDIA Ampere (A100 example)     | L2                             | per accelerator       | 2020-05              | 7    |

Sources:

1. AMD MI350X / MI355X [cache specification](https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/optimization/workload-optimization.html) and [announcement](https://newsroom.amd.com/news/amd-unveils-vision-for-an-open-ai-ecosystem-detai/)
2. AMD MI300X / MI325X [cache specification](https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/optimization/workload-optimization.html) and [announcement](https://www.amd.com/en/newsroom/press-releases/2024-10-10-amd-delivers-leadership-ai-performance-with-amd-in.html)
3. [AMD Instinct MI455X specifications and announcement](https://www.amd.com/en/products/accelerators/instinct/mi400/mi455x.html)
4. NVIDIA Blackwell [cache specification](https://docs.nvidia.com/cuda/blackwell-tuning-guide/index.html) and [announcement](https://nvidianews.nvidia.com/news/nvidia-blackwell-platform-arrives-to-power-a-new-era-of-computing)
5. Intel Gaudi3 [cache specification](https://www.intel.com/content/www/us/en/content-details/817486/intel-gaudi-3-ai-accelerator-white-paper.html) and [announcement](https://newsroom.intel.com/artificial-intelligence/vision-2024-enterprise-ai-gaudi-3-open-systems-strategy)
6. NVIDIA Hopper [cache specification](https://docs.nvidia.com/cuda/hopper-tuning-guide/index.html) and [announcement](https://nvidianews.nvidia.com/news/nvidia-announces-dgx-h100-systems-worlds-most-advanced-enterprise-ai-infrastructure)
7. NVIDIA Ampere [cache specification](https://docs.nvidia.com/cuda/ampere-tuning-guide/index.html) and [announcement](https://nvidianews.nvidia.com/news/nvidias-new-ampere-data-center-gpu-in-full-production)

The second table preserves vendor-native local resources. It is sorted by **Vendor** ascending, then by **Approx. announced** descending.

| Vendor | Accelerator / architecture | Approx.<br>announced | Vendor-reported local resource                  | Scope               | Ref. |
| :----- | :------------------------- | :------------------- | :---------------------------------------------- | :------------------ | :--- |
| AMD    | MI455X                     | 2026-06              | not disclosed in the cited public specification |                     | 1    |
| AMD    | MI350X / MI355X            | 2025-06              | 32KiB L1 data cache; 4MiB L2 cache              | per CU; per XCD     | 2    |
| AMD    | MI300X / MI325X            | 2024-10              | 32KiB L1 data cache; 4MiB L2 cache              | per CU; per XCD     | 3    |
| Intel  | Gaudi3                     | 2024-04              | 24MiB configurable cache                        | per DCORE; 4 DCOREs | 4    |
| Intel  | Gaudi2                     | 2022-05              | 48MiB software-managed SRAM                     | per accelerator     | 5    |
| NVIDIA | Blackwell (GB200 example)  | 2024-03              | 256KB combined L1/texture/shared memory         | per SM              | 6    |
| NVIDIA | Hopper (H100 example)      | 2022-03              | 256KiB combined L1/texture/shared memory        | per SM              | 7    |
| NVIDIA | Ampere (A100 example)      | 2020-05              | 192KiB combined L1/texture/shared memory        | per SM              | 8    |

Sources:

1. [AMD Instinct MI455X specifications and announcement](https://www.amd.com/en/products/accelerators/instinct/mi400/mi455x.html)
2. AMD MI350X / MI355X [cache specification](https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/optimization/workload-optimization.html) and [announcement](https://newsroom.amd.com/news/amd-unveils-vision-for-an-open-ai-ecosystem-detai/)
3. AMD MI300X / MI325X [cache specification](https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/optimization/workload-optimization.html) and [announcement](https://www.amd.com/en/newsroom/press-releases/2024-10-10-amd-delivers-leadership-ai-performance-with-amd-in.html)
4. Intel Gaudi3 [cache specification](https://www.intel.com/content/www/us/en/content-details/817486/intel-gaudi-3-ai-accelerator-white-paper.html) and [announcement](https://newsroom.intel.com/artificial-intelligence/vision-2024-enterprise-ai-gaudi-3-open-systems-strategy)
5. Intel Gaudi2 [architecture specification](https://docs.habana.ai/en/latest/Gaudi_Overview/Gaudi_Architecture.html) and [announcement](https://www.intel.com/content/www/us/en/developer/articles/technical/habana-gaudi2-processor-for-deep-learning.html)
6. NVIDIA Blackwell [cache specification](https://docs.nvidia.com/cuda/blackwell-tuning-guide/index.html) and [announcement](https://nvidianews.nvidia.com/news/nvidia-blackwell-platform-arrives-to-power-a-new-era-of-computing)
7. NVIDIA Hopper [cache specification](https://docs.nvidia.com/cuda/hopper-tuning-guide/index.html) and [announcement](https://nvidianews.nvidia.com/news/nvidia-announces-dgx-h100-systems-worlds-most-advanced-enterprise-ai-infrastructure)
8. NVIDIA Ampere [cache specification](https://docs.nvidia.com/cuda/ampere-tuning-guide/index.html) and [announcement](https://nvidianews.nvidia.com/news/nvidias-new-ampere-data-center-gpu-in-full-production)

The third table restores the per-product detail from the earlier comparison while separating vendor-native scope from derived distributed capacity. It is sorted by **Vendor** ascending, then by **Accelerator / product** ascending. `Distributed capacity` is arithmetic across private units and does not imply that one operation can access it as a single shared cache.

| Vendor | Accelerator / product             | Vendor-native detail                                 | Distributed capacity       | Shared cache / LLC        | Qualification of the earlier entry                                        | Ref. |
| :----- | :-------------------------------- | :--------------------------------------------------- | :------------------------- | :------------------------ | :------------------------------------------------------------------------ | :--- |
| AMD    | MI300X                            | 32KiB L1/CU; 4MiB L2/XCD; 8 XCDs                     | 32MiB L2; L1 not derived   | 256MiB Infinity Cache     | Earlier 0.25MiB L1 total multiplied a per-CU value by the eight-XCD count | 1    |
| AMD    | MI325X                            | 32KiB L1/CU; 4MiB L2/XCD; 8 XCDs                     | 32MiB L2; L1 not derived   | 256MiB Infinity Cache     | Earlier 0.25MiB L1 total multiplied a per-CU value by the eight-XCD count | 1    |
| AMD    | MI350X / MI355X                   | 32KiB L1/CU; 4MiB L2/XCD; 8 XCDs                     | 32MiB L2; L1 not derived   | 256MiB Infinity Cache     | Earlier 0.25MiB L1 total multiplied a per-CU value by the eight-XCD count | 1    |
| Intel  | Gaudi2                            | 48MiB software-managed SRAM per accelerator          | not applicable             | no conventional GPU LLC   | Earlier 48MiB L2 label is retained here with its software-managed meaning | 2    |
| Intel  | Gaudi3                            | 24MiB configurable cache/DCORE; 4 DCOREs             | 96MiB                      | configurable L3 or 4 L2s  | Earlier 24MiB x 4 = 96MiB arithmetic is retained with its cache mode      | 3    |
| NVIDIA | A100 PCIe                         | 192KiB combined L1/texture/shared memory/SM; 108 SMs | 20.25MiB                   | 40MiB L2                  | Earlier row said 128KiB/SM, but its 20.25MiB total used 192KiB/SM         | 4    |
| NVIDIA | A100 SXM                          | 192KiB combined L1/texture/shared memory/SM; 108 SMs | 20.25MiB                   | 40MiB L2                  | Earlier row said 128KiB/SM, but its 20.25MiB total used 192KiB/SM         | 4    |
| NVIDIA | B200 SXM                          | not disclosed in the cited product-specific form     | not derived                | not disclosed             | Earlier `???` placeholder is retained as `not disclosed`                  | 5    |
| NVIDIA | B300 SXM                          | not disclosed in the cited product-specific form     | not derived                | not disclosed             | Earlier `???` placeholder is retained as `not disclosed`                  | 5    |
| NVIDIA | GH100 full implementation         | 256KiB combined L1/texture/shared memory/SM; 144 SMs | 36MiB                      | up to 60MB L2             | Earlier `GH100 SXM` mixed 132 enabled SMs with the full-die 60MB L2       | 6, 7 |
| NVIDIA | GH200 SXM (original label)        | uses its installed Hopper GPU cache hierarchy        | not derived                | use the GPU configuration | Earlier 256KiB x 132 = 33MiB and 60MiB L2 mixed product/full-die scopes   | 6, 7 |
| NVIDIA | H100 SXM                          | 256KiB combined L1/texture/shared memory/SM; 132 SMs | 33MiB                      | 50MiB L2                  | Earlier 192KiB x 132 = 24.75MiB distributed-capacity value is preserved   | 6, 7 |
| NVIDIA | H200 NVL                          | 256KiB combined L1/texture/shared memory/SM; 132 SMs | 33MiB                      | 60MiB L2                  | New row                                                                   | 8    |
| NVIDIA | H200 SXM                          | 256KiB combined L1/texture/shared memory/SM; 132 SMs | 33MiB                      | 50MiB L2                  | Earlier 192KiB x 132 = 24.75MiB distributed-capacity value is preserved   | 6, 7 |

Sources:

1. [AMD Instinct MI300 Series / MI350 Series workload optimization](https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/optimization/workload-optimization.html)
2. [Intel Gaudi architecture](https://docs.habana.ai/en/latest/Gaudi_Overview/Gaudi_Architecture.html)
3. [Intel Gaudi3 white paper](https://www.intel.com/content/www/us/en/content-details/817486/intel-gaudi-3-ai-accelerator-white-paper.html)
4. [NVIDIA Ampere Tuning Guide](https://docs.nvidia.com/cuda/ampere-tuning-guide/index.html)
5. [NVIDIA Blackwell Tuning Guide](https://docs.nvidia.com/cuda/blackwell-tuning-guide/index.html)
6. [NVIDIA Hopper Tuning Guide](https://docs.nvidia.com/cuda/hopper-tuning-guide/index.html)
7. [NVIDIA Hopper architecture white paper](https://resources.nvidia.com/en-us-hopper-architecture/nvidia-h100-tensor-c)
8. [NVIDIA H200 specifications](https://www.nvidia.com/en-us/data-center/h200/)

When comparing these specifications:

- First compare the scope. A per-SM or per-CU cache is private to a local compute unit, whereas an L2, L3, LLC, or Infinity Cache may be shared by a much larger part of the accelerator.
- Check the semantics. A hardware-managed cache, configurable shared memory, and software-managed SRAM may have similar capacities while requiring very different programming and access patterns.
- Don't treat the sum of private caches as one large shared cache. Such a total describes physical capacity, but not how much cache any one operation can access.
- Capacity is only one factor. Cache bandwidth, latency, associativity, sharing domain, and the workload's hit rate can matter more, so use workload-representative benchmarks for performance comparisons.

Notes:

1. AMD provides L3 AMD Infinity Cache which it also calls Last Level Cache (LLC) in the specs

2. Gaudi has a different architecture than a GPU. In Gaudi's case, the MME and TPC have private buffers that perform some of the functions of an L1 cache, called Suspension Buffers. The main function that these buffers provide is data reuse from the buffer instead of reading the same data multiple times from L2/L3/HBM. Both Gaudi2 and Gaudi3 have the same Suspension Buffers for the TPC and MME.

3. Gaudi2 doesn't have a conventional GPU cache hierarchy. It has scratchpad SRAM, meaning that software determines what goes in or out of the SRAM. There are dedicated DMA engines that software needs to program to perform the data movement between SRAM and HBM.

4. Gaudi3's 96MiB cache can be configured by software to be either a single L3 cache or 4 slices of 24MiB L2 cache (this is at tensor-level granularity). L2 configuration is 2x faster than L3.



### Clock speed

Also known as [clock rate](https://en.wikipedia.org/wiki/Clock_rate) this spec tells us at which frequency the card runs. As hardware becomes faster newer generations will typically increase the clock speed.

Accelerator specifications may publish a base clock, a boost or peak clock, or no compute clock at all:

- A base clock is a vendor-defined nominal operating point, not the minimum idle clock.
- A boost, peak, or maximum clock is a vendor-defined upper operating target. It is not guaranteed under every workload because the actual frequency depends on the accelerator SKU, power limit, temperature, and workload.

Clock frequency is useful for [calculating theoretical TFLOPS](#how-to-calculate-theoretical-tflops) within an architecture, but raw MHz alone does not rank performance across different architectures.

The same accelerator family may also have different clock rates across SKUs and system configurations, so always check the clock of your specific accelerator.

The table is sorted by compute clock, highest first. Products whose vendors do not disclose a compute clock follow alphabetically. `not disclosed` means that the linked product specification did not publish a compute clock when checked on 2026-07-28, and in the Tensor Core Clock column that the clock was neither published nor derivable from published specifications when checked on 2026-12-17.

The Tensor Core Clock column is the clock at which the matrix units - NVIDIA's Tensor Cores, AMD's Matrix Cores and Intel's MMEs - reach the published dense peak; FP8, FP16, BF16 and TF32 all give the same clock. It is the clock to use for [calculating theoretical TFLOPS](#how-to-calculate-theoretical-tflops) and the reference clock of [TFU](../../training/performance/README.md#tfu). `nvidia-smi` and NVML report the compute clock, not this one. Where the vendor doesn't publish the Tensor Core clock, it is worked back from the published peak through the TFLOPS calculation, as the row's note explains.

**Generally available:**

| Accelerator      | Compute Clock (MHz) | Tensor Core Clock (MHz) | Notes                                           |
| :--------------- | ------------------: | ----------------------: | :---------------------------------------------- |
| AMD MI355X       |                2400 |                    2400 | 1; Peak Engine Clock                            |
| AMD MI350X       |                2200 |                    2200 | 14; Peak Engine Clock                           |
| AMD MI300X       |                2100 |                    2100 | 3; Peak Engine Clock                            |
| AMD MI325X       |                2100 |                    2100 | 4; Peak Engine Clock                            |
| NVIDIA GB300 SXM |                2070 |                    2008 | 8,15,17; NVIDIA's TFU reference clock           |
| NVIDIA GB200 SXM |                2062 |                    2008 | 5,15; device-reported maximum SM clock          |
| NVIDIA B300 SXM  |                2032 |                    1856 | 5,15; device-reported maximum SM clock          |
| NVIDIA H200 SXM  |                1980 |                    1830 | 5,12; device-reported maximum SM clock          |
| NVIDIA H100 SXM  |                1980 |                    1830 | 12; GPU Boost Clock                             |
| NVIDIA B200 SXM  |                1965 |                    1856 | 5,15; device-reported maximum SM clock          |
| Intel Gaudi2     |                1650 |                    1650 | 6,10,11; device-reported MME clock; TPC=1800    |
| Intel Gaudi3     |                1600 |                    1750 | 6,10,11,16; device-reported MME clock; TPC=1600 |
| NVIDIA A100 SXM  |                1410 |                    1410 | 7; GPU Boost Clock                              |
| NVIDIA A100 PCIe |                1410 |                    1410 | 7; GPU Boost Clock                              |
| NVIDIA H200 NVL  |       not disclosed |           not disclosed | 13                                              |
| NVIDIA Rubin GPU |       not disclosed |           not disclosed | 9                                               |

**Announced, availability not confirmed:**

| Accelerator      | Compute Clock (MHz) | Tensor Core Clock (MHz) | Notes                                           |
| :--------------- | ------------------: | ----------------------: | :---------------------------------------------- |
| AMD MI455X       |                2400 |                    2400 | 2; Peak Engine Clock                            |

Notes:

1. [AMD Instinct MI355X specifications](https://www.amd.com/en/products/accelerators/instinct/mi350/mi355x.html)
2. [AMD Instinct MI455X specifications](https://www.amd.com/en/products/accelerators/instinct/mi400/mi455x.html). AMD publishes no Matrix Core count for MI455X, so its Peak Engine Clock can't be checked against its 5PFLOPS BF16 spec through [the TFLOPS calculation](#how-to-calculate-theoretical-tflops).
3. [AMD Instinct MI300X specifications](https://www.amd.com/en/products/accelerators/instinct/mi300/mi300x.html)
4. [AMD Instinct MI325X specifications](https://www.amd.com/en/products/accelerators/instinct/mi300/mi325x.html)
5. [NVIDIA System Management Interface documentation](https://docs.nvidia.com/deploy/nvidia-smi/)
6. [Intel Gaudi `hl-smi` documentation](https://docs.habana.ai/en/latest/Management_and_Monitoring/Embedded_System_Tools_Guide/System_Management_Interface_Tool.html)
7. [NVIDIA A100 architecture white paper](https://images.nvidia.com/aem-dam/en-zz/Solutions/data-center/nvidia-ampere-architecture-whitepaper.pdf)
8. [NVIDIA GB300 NVL72 specifications](https://www.nvidia.com/en-us/data-center/gb300-nvl72/)
9. [NVIDIA Vera Rubin NVL72 specifications](https://www.nvidia.com/en-us/data-center/vera-rubin-nvl72/)
10. [Intel Gaudi architecture documentation](https://docs.habana.ai/en/latest/Gaudi_Overview/Gaudi_Architecture.html)
11. Intel Gaudi exposes separate clocks for its Matrix Multiplication Engine (MME) and Tensor Processing Core (TPC).
12. 1830MHz is the H100 SXM "GPU Boost Clock for FP8, FP16, BF16, TF32 Tensor Core Ops" in Table 3 of NVIDIA's [H100 Tensor Core GPU Architecture white paper](https://resources.nvidia.com/en-us-hopper-architecture/nvidia-h100-tensor-c). The 1980MHz that is often quoted is the same table's boost clock for FP64 Tensor Core ops and for FP32 and FP64 work outside the Tensor Cores. 1830MHz reproduces the 989TFLOPS bf16 spec exactly through the [TFLOPS calculation](#how-to-calculate-theoretical-tflops), where 1980MHz would give 1070. NVIDIA publishes no clock for H200 SXM, but it has the same 989TFLOPS bf16 spec and the same 132 SMs, so the calculation gives the same 1830MHz.
13. [NVIDIA H200 specifications](https://www.nvidia.com/en-us/data-center/h200/) publish no clock for H200 NVL. Its 835TFLOPS bf16 spec works back to about 1545MHz through the [TFLOPS calculation](#how-to-calculate-theoretical-tflops), if it has the same 132 SMs as H200 SXM, which NVIDIA doesn't publish for the NVL either.
14. [AMD Instinct MI350X specifications](https://www.amd.com/en/products/accelerators/instinct/mi350/mi350x.html)
15. NVIDIA publishes no Tensor Core clock for Blackwell, so these are worked back from the published dense BF16 specs at 8192 BF16 FLOPs per clock per SM, twice Hopper's 4096, the rate the [FlashAttention-4 paper](https://proceedings.mlsys.org/paper_files/paper/2026/file/ae8b0b5838ba510daff1198474e7b984-Paper-Conference.pdf) gives. B200 has 148 SMs, and its 2250TFLOPS (the [HGX page](https://www.nvidia.com/en-us/data-center/hgx/) gives 36PFLOPS sparse for 8 GPUs) works back to 1856MHz; at its 1965MHz maximum SM clock the spec would need 7737 FLOPs per clock per SM, an unlikely rate next to A100's 2048 and H100's 4096. GB200's 2500TFLOPS (the [GB200 NVL72 specifications](https://www.nvidia.com/en-us/data-center/gb200-nvl72/) give 360PFLOPS sparse for 72 GPUs) works back to 2008MHz with 152 SMs. NVIDIA doesn't publish GB200's SM count; 152 is not official but what GB200 users report, e.g. [OpenXLA's GB200 device spec](https://github.com/openxla/xla/blob/3f96d2c8/xla/backends/gpu/target_config/specs/gb200.txtpb), an [NVIDIA Developer Forums post](https://forums.developer.nvidia.com/t/gb200-directmanagedmemaccessfromhost-set-to-0/379280) and [NVIDIA/cudnn-frontend PR 314](https://github.com/NVIDIA/cudnn-frontend/pull/314). GB300 has the same 2500TFLOPS (the [GB300 NVL72 specifications](https://www.nvidia.com/en-us/data-center/gb300-nvl72/) give 360PFLOPS sparse for 72 GPUs) and, as users report, the same 152 SMs, e.g. [flashinfer PR 6108](https://github.com/flashinfer-ai/flashinfer/pull/6108) and [Latrix Labs' flash-hadamard benchmarks](https://docs.latrixlabs.com/flash-hadamard/performance/blackwell-benchmarks), so it works back to the same 2008MHz. B300 has 148 SMs, as read on a B300 SXM6 AC, and the same 2250TFLOPS as B200, so it works back to the same 1856MHz.
16. Gaudi 3's 1835TFLOPS BF16 spec needs an MME clock of 1750MHz through [the TFLOPS calculation](#how-to-calculate-theoretical-tflops), while the device reports 1600MHz.
17. Table 2 of NVIDIA's [Measure GPU Compute Efficiency at Scale with NVIDIA Tensor Flop Utilization](https://developer.nvidia.com/blog/measure-gpu-compute-efficiency-at-scale-with-nvidia-tensor-flop-utilization/) lists 2070MHz as the reference clock it uses for GB300. For B200 and GB200 the same table lists their device-reported maximum SM clocks, 1965MHz and 2062MHz, so 2070MHz is likely GB300's, though the post doesn't say so.


Here is how to get the actual clock speed (in particular when your accelerator is under load):

- NVIDIA: `nvidia-settings -q GPUCurrentClockFreqs` with X-server, or `nvidia-smi -q -d CLOCK -i 0 | grep -B2 " SM " | head -3` for headless (adapt `-i 0` if not measuring gpu0, or remove it to show all available GPUs). Remove the `grep` to get the full output - `Max Clocks` shows the theoretical clock. Here is a continuous log of the same with timestamps: `nvidia-smi --query-gpu=index,timestamp,power.draw,clocks.sm,clocks.mem,clocks.gr --format=csv -l 1 -i 0`
- AMD: `rocm-smi -g` for actual and `amd-smi metric --clock` for theoretical
- Intel: `hl-smi -Q clocks.current.soc --format=csv` for actual and `hl-smi -Q clocks.max.soc --format=csv` or `hl-smi -Q clocks.limit.soc --format=csv` for theoretical



### Power consumption

Accelerator vendors publish power specifications under several names: Thermal Design Power or Thermal Design Parameter (TDP), Total Graphics Power (TGP), and Typical Board Power or Total Board Power (TBP).

These terms are related because each describes a power or thermal envelope used to provision electricity and cooling. The underlying physical scopes can be nested: chip or package, accelerator board or module, then complete system. A broader scope includes more components, but the acronym alone does not reliably identify that scope. TDP, TGP, and TBP therefore cannot be universally ordered or converted.

Where vendor documentation defines the scope and qualifier, the relationship is useful:

- [NVIDIA defines TGP](https://docs.nvidia.com/mission-control/docs/systems-administration-guide/2.3.0/wpps/concepts.html#tgp-total-graphics-power) as the total electrical power for the GPU core, onboard memory, and supporting board circuitry. Its [DGX B200 power controls](https://docs.nvidia.com/dgx/dgxb200-user-guide/power-capping.html) separately expose a 1000W maximum TGP, a 700W default set point, the configured set point, and current measured power.
- [AMD lists MI250X](https://www.amd.com/en/products/accelerators/instinct/mi200/mi250x.html) with 500W TDP and 560W peak TBP, so for this OAM module the published peak TBP is 60W above its TDP.
- NVIDIA's [GB300 rack-planning example](https://docs.nvidia.com/mission-control/docs/systems-administration-guide/2.3.0/prs/faq.html) adds four 1.4kW GPUs and a 1kW CPU into a 6.6kW managed node budget, adds 0.9kW of static node power, then multiplies the resulting 7.5kW node budget by 18 nodes to obtain a 135kW rack budget.

These examples are product-specific relationships, not conversion rules. Before comparing values, check whether the specification describes electrical input or thermal design, which components it includes, and whether the value is typical, default, maximum, peak, or configurable. Actual draw varies with workload and the configured power limit.

If you're a cloud compute user you normally don't care about these values because power consumption is already included in your package. For those who [host their own hardware](../../insights/rent-or-buy-gpus/README.md#what-owning-costs-besides-the-hardware), these values help determine how much power and cooling to provision without power-limit or thermal throttling.

Beyond sizing power and cooling infrastructure, these specifications can also help explain sustained performance. With adequate cooling, more power headroom may reduce power-limit throttling and allow an accelerator to sustain higher performance, but a higher power specification alone does not prove faster compute or better efficiency. Efficiency requires comparable work-per-energy measurements such as FLOP/J or tokens/J. For example, AMD publishes the same peak arithmetic throughput for MI325X and MI300X, but MI325X pairs a 1000W rather than 750W peak TBP with 33% more HBM capacity and 13% more memory bandwidth; its nominal peak arithmetic per watt is therefore 25% lower, while measured efficiency may differ on memory-bound workloads.

The table is sorted by **Power spec (W)**, highest first, followed by `N/A` entries. Values are per accelerator rather than per node or rack. `N/A` means that the cited specification did not publish a product power value when checked on 2026-07-29.

**Generally available:**

| Accelerator           | Power<br>spec (W) | Vendor term                 | Notes                    |
| :-------------------- | ----------------: | :-------------------------- | :----------------------- |
| NVIDIA GB300 SXM      |              1400 | per-GPU maximum power       | 1                        |
| AMD MI355X            |              1400 | Typical Board Power         | 2                        |
| NVIDIA GB200 SXM      |              1200 | per-GPU maximum power       | 1                        |
| NVIDIA B300 SXM       |              1100 | maximum TDP                 | 6; configurable          |
| AMD MI325X            |              1000 | Typical Board Power         | 3; peak                  |
| AMD MI350X            |              1000 | Typical Board Power         | 4                        |
| NVIDIA B200 SXM       |              1000 | maximum TGP                 | 5                        |
| Intel Gaudi3          |               900 | TDP                         | 7                        |
| AMD MI300X            |               750 | Typical Board Power         | 8; peak                  |
| NVIDIA H100 SXM       |               700 | maximum TDP                 | 9                        |
| NVIDIA H200 SXM       |               700 | maximum TDP                 | 10                       |
| AMD MI350P            |               600 | maximum Typical Board Power | 11; configurable to 450W |
| Intel Gaudi2          |               600 | TDP                         | 12                       |
| NVIDIA H200 NVL       |               600 | maximum TDP                 | 10                       |
| NVIDIA RTX PRO 6000   |               600 | maximum power consumption   | 13; configurable         |
| AMD MI250X            |               560 | Typical Board Power         | 14; peak; 500W TDP       |
| NVIDIA H100 NVL       |               400 | maximum TDP                 | 9; configurable 350-400W |
| NVIDIA A100 SXM       |               400 | maximum TDP                 | 15; CTS up to 500W       |
| NVIDIA L40S           |               350 | maximum power consumption   | 16                       |
| NVIDIA A100 PCIe      |               300 | maximum TDP                 | 15                       |
| AWS Trainium2 / Ultra |               N/A |                             | 18                       |
| AWS Trainium3         |               N/A |                             | 22                       |
| Google TPUs           |               N/A |                             | 20                       |
| NVIDIA Rubin GPU      |               N/A |                             | 19                       |

**Announced, availability not confirmed:**

| Accelerator           | Power<br>spec (W) | Vendor term                 | Notes                    |
| :-------------------- | ----------------: | :-------------------------- | :----------------------- |
| Intel GPU D270        |               350 | power envelope              | 21                       |
| AMD MI455X            |               N/A |                             | 17                       |

Notes:

1. [NVIDIA Mission Control power-management FAQs](https://docs.nvidia.com/mission-control/docs/systems-administration-guide/2.3.0/prs/faq.html)
2. [AMD Instinct MI355X specifications](https://www.amd.com/en/products/accelerators/instinct/mi350/mi355x.html)
3. [AMD Instinct MI325X specifications](https://www.amd.com/en/products/accelerators/instinct/mi300/mi325x.html)
4. [AMD Instinct MI350X specifications](https://www.amd.com/en/products/accelerators/instinct/mi350/mi350x.html)
5. [NVIDIA DGX B200 power capping](https://docs.nvidia.com/dgx/dgxb200-user-guide/power-capping.html)
6. [NVIDIA Blackwell Ultra datasheet](https://resources.nvidia.com/en-us-blackwell-architecture/blackwell-ultra-datasheet) - HGX B300's maximum TDP is "Configurable up to 1,100 W" per GPU (GB300's up to 1,400 W). On 2026-12-17, `nvidia-smi` on a B300 SXM6 AC in an 8-GPU node reported 1100W as both its default and maximum power limit.
7. [Intel Gaudi 3 AI accelerator white paper](https://www.intel.com/content/www/us/en/content-details/817486/intel-gaudi-3-ai-accelerator-white-paper.html)
8. [AMD Instinct MI300X specifications](https://www.amd.com/en/products/accelerators/instinct/mi300/mi300x.html)
9. [NVIDIA H100 specifications](https://www.nvidia.com/en-us/data-center/h100/)
10. [NVIDIA H200 specifications](https://www.nvidia.com/en-us/data-center/h200/)
11. [AMD Instinct MI350P specifications](https://www.amd.com/en/products/accelerators/instinct/mi350/mi350p.html)
12. [Intel Gaudi 2 AI accelerator white paper](https://www.intel.com/content/www/us/en/content-details/839363/intel-gaudi-2-ai-accelerators-white-paper.html)
13. [NVIDIA RTX PRO 6000 Blackwell Server Edition specifications](https://www.nvidia.com/en-us/data-center/rtx-pro-6000-blackwell-server-edition/)
14. [AMD Instinct MI250X specifications](https://www.amd.com/en/products/accelerators/instinct/mi200/mi250x.html)
15. [NVIDIA A100 specifications](https://www.nvidia.com/en-us/data-center/a100/)
16. [NVIDIA L40S specifications](https://www.nvidia.com/en-us/data-center/l40s/)
17. [AMD Instinct MI455X specifications](https://www.amd.com/en/products/accelerators/instinct/mi400/mi455x.html)
18. [AWS Trainium2 architecture documentation](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/about-neuron/arch/neuron-hardware/trainium2.html)
19. [NVIDIA Vera Rubin NVL72 specifications](https://www.nvidia.com/en-us/data-center/vera-rubin-nvl72/)
20. Google doesn't publish power consumption specs for recent TPUs, the older ones can be found [here](https://en.wikipedia.org/wiki/Tensor_Processing_Unit#Products)
21. Intel GPU D270 (Crescent Island) - Intel specifies a 350W air-cooled PCIe 5.0 x16 design. See [note 30 in the TFLOPS table](#tflops-comparison-table) for sources.
22. [AWS Trainium3 architecture documentation](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/platforms/arch/neuron-hardware/trainium3.html)


#### Supplying power to your own cards

Some high end consumer GPU cards have 2 and sometimes 3 PCIe 8-Pin power sockets. Make sure you have as many independent 12V PCIe 8-Pin cables plugged into the card as there are sockets. Do not use the 2 splits at one end of the same cable (also known as pigtail cable). That is if you have 2 sockets on the GPU, you want 2 PCIe 8-Pin cables going from your PSU to the card and not one that has 2 PCIe 8-Pin connectors at the end! You won't get the full performance out of your card otherwise.

Each PCIe 8-Pin power cable needs to be plugged into a 12V rail on the PSU side and can supply up to 150W of power.

Some other cards may use a PCIe 12-Pin connectors, and these can deliver up to 500-600W of power.

Low end cards may use 6-Pin connectors, which supply up to 75W of power.

Additionally you want the high-end PSU that has stable voltage. Some lower quality ones may not give the card the stable voltage it needs to function at its peak.

And of course the PSU needs to have enough unused Watts to power the card.


### Cooling

The only important practical understanding for cooling is that if the accelerators aren't kept cool they will throttle their compute clock and slow everything down and could even crash sometimes, albeit throttling is supposed to prevent that.

It's hard to tell the exact best temperature to strive for when a GPU is heavily loaded, but probably anything under +80C is good, but lower is better - perhaps 70-75C is an excellent range to be in. The throttling down is likely to start at around 84-90C. But other than throttling performance a prolonged very high temperature is likely to reduce the lifespan of a GPU.

It's important to understand that on modern GPUs throttling is not just a hard cliff at the thermal limit, the boost clock itself is a continuous function of temperature (and power and current). NVIDIA's GPU Boost (and AMD's equivalent on Instinct) continuously samples die temperature, board power, and per-rail current, and picks the highest stable point on the chip's [V-F-T curve](#silicon-lottery) that fits inside all of those budgets. Cross any one of them and the clock steps down; come back under and it steps back up. Which budget binds first depends on the workload: a heavy matmul usually hits the power cap first, and then a cooler GPU gains little until it gets close to its slowdown temperature (see the measured example below). A GPU that does run hot - one with a poorly seated heatsink or blocked airflow - hits its temperature budget first and becomes an obvious straggler.

**What temperature does below the throttle point - a measured example.** On an 8x H200 node and an 8x B200 node we ran the same matmul on all 8 GPUs at once for 10 minutes, starting from a cool idle, and logged each GPU's temperature, power, clock and the driver's clock-limit reasons every second. Throughout the run every GPU was held back by its power cap (700 W on H200, 1000 W on B200), never by its temperature: the thermal slowdown flags never fired, and the GPUs peaked at 65–75°C, 11–26°C below their slowdown point (the hottest H200 GPU came within 6°C). While each GPU warmed up by 10–13°C its clock barely moved - by a median of 0.3 MHz per °C on H200 and 1 MHz per °C on B200 - which cost a median of under 1% of its throughput over the whole warm-up, and about 2% on the most affected B200 GPU. The GPUs in the hot slots ran 8–11°C hotter than those in the cool ones, yet that difference accounts for only 2 of the 40 MHz between the H200 GPUs' clocks and 11 of the 142 MHz between the B200 ones; the rest is the chip (see [Silicon lottery](#silicon-lottery)). These are the numbers of these two nodes, and they might be different for a different set of GPUs, but the pattern should hold: on a power-capped workload like a large matmul, a GPU comfortably below its slowdown temperature gains almost nothing from running cooler, and cooling pays off by keeping a GPU away from its slowdown point, where temperature does take over the clock. To see which limit is holding your GPU back, run `nvidia-smi --query-gpu=temperature.gpu,temperature.gpu.tlimit,clocks_event_reasons.sw_power_cap,clocks_event_reasons.sw_thermal_slowdown,clocks_event_reasons.hw_thermal_slowdown --format=csv -l 1` under load: `temperature.gpu.tlimit` is how many °C the GPU is below its maximum operating temperature.

For NVIDIA GPUs to check if your GPU gets throttled down, run `nvidia-smi -q -d PERFORMANCE` - if `SW Thermal Slowdown` or some other entries are `Active` - then your are not getting the full performance of your GPU and you need to investigate better cooling.



## High end accelerators for ML workloads

### Cloud accelerators

Most common accelerators that can be either rented on compute clouds or purchased:

NVIDIA:
- [Vera Rubin NVL72](https://www.nvidia.com/en-us/data-center/vera-rubin-nvl72/) -- the 72 GPUs supernode at NVLink speed with Vera Rubin - 36x blocks of 2x Rubin GPU + Vera CPU
- [GB300 NVL72](https://www.nvidia.com/en-us/data-center/gb300-nvl72/) - the 72 GPUs supernode at NVLink speed with Blackwell Ultra GPUs (Grace Blackwell Ultra - 36x blocks of 2x Blackwell Ultra GPU + Grace CPU)
- [GB200 NVL72](https://www.nvidia.com/en-us/data-center/gb200-nvl72/) - the 72 GPUs supernode at NVLink speed with Blackwell GPUs. (Grace Blackwell - 36 superchips, each 2 Blackwell GPUs + a Grace CPU)
- [B300](https://www.nvidia.com/en-us/data-center/hgx/) - NVIDIA publishes official HGX B300 platform specs and lists it as shipping, as of 2026-07-31:
  - They are 8-GPU board figures: 144PFLOPS FP4 sparse and 108PFLOPS dense, 2.1TB total memory (270GB per GPU, not 2.1TB/8) and 14.4TBps total NVLink.
  - HBM bandwidth isn't on that page; the [DGX B300 datasheet](https://resources.nvidia.com/en-us-dgx-systems/dgx-b300-datasheet) has it.
  - B300 cuts FP64 hard: 10TFLOPS for HGX B300 against 296TFLOPS for HGX B200, per the same HGX page, so it is not a strict upgrade for double-precision work.
- [B200](https://www.nvidia.com/en-us/data-center/hgx/) - like B300, official HGX B200 platform specs are published and it is shipping (144PFLOPS FP4 sparse and 72PFLOPS dense, 1.4TB total memory (1.44TB, or 180GB per GPU, in the [HGX reference architecture](https://docs.nvidia.com/reference-architectures/hgx-ai-factory-h100-h200-b200/components)), 14.4TBps total NVLink), with the [DGX B200 datasheet](https://resources.nvidia.com/en-us-dgx-systems/dgx-b200-datasheet) filling in what the platform page omits.
- [H200](https://www.nvidia.com/en-us/data-center/h200/) - mainly the same as H100, but with more and faster memory! Widely available as of 2026-07-31.
- [H100](https://www.nvidia.com/en-us/data-center/h100) - 2-3x faster than A100 (half precision), and adds fp8, which A100 lacks; has been available on all Tier-1 compute clouds since Q4-2023.
- [GH200](https://www.nvidia.com/en-us/data-center/grace-hopper-superchip/) - 2 chips on one card - (1) Hopper GPU w/ 96GB HBM3 or 144GB HBM3e + (2) Grace CPU, up to 624GB of memory combined - available as of 2026-07-31. Do not confuse with H200, which is a different card.
- [L40S](https://www.nvidia.com/en-us/data-center/l40s/) - a powerful card that is supposed to be more than 2x cheaper than H100, and it's more powerful than A100.
- [A100](https://www.nvidia.com/en-us/data-center/a100/#specifications) - huge availability, but already getting outdated. But given the much lower cost than H100 this is still a great GPU.

AMD:
- [MI455X](https://www.amd.com/en/products/accelerators/instinct/mi400/mi455x.html) ~= Rubin, a little above it on AMD's projected numbers, and not generally available as of 2026-12. See the [TFLOPS](#tflops) and [memory](#accelerator-memory-size-and-speed) tables, where it sits in the `Announced, availability not confirmed` half
- [MI355X](https://www.amd.com/en/products/accelerators/instinct/mi350/mi355x.html) ~= B200 - just starting to emerge, mainly on Tier-2 clouds
- [MI350X](https://www.amd.com/en/products/accelerators/instinct/mi350/mi350x.html) ~= B200 - the same silicon as MI355X, air-cooled at 1000W and 2200MHz; rentable on demand on Tier-2 clouds as of 2026-10-07
- [MI325X](https://www.amd.com/en/products/accelerators/instinct/mi300/mi325x.html) ~= H200 - available mainly on Tier-2 clouds
- [MI300X](https://www.amd.com/en/products/accelerators/instinct/mi300/mi300x.html) ~= H100 - available mainly on Tier-2 clouds (lots of new startups)
- [MI250](https://www.amd.com/en/products/accelerators/instinct/mi200/mi250.html) ~= A100 - very few clouds have them


Intel:
- Falcon Shores - canceled
- [Gaudi3](https://habana.ai/products/gaudi3/), somewhat below B200 theoretical TFLOPS-wise - already available on Intel cloud - [spec](https://www.intel.com/content/www/us/en/content-details/817486/intel-gaudi-3-ai-accelerator-white-paper.html)
- GPU D-series / D270 (Crescent Island) - inference GPU, launched OCP 2026, sampling H2-2026; 160GB LPDDR5X (ODM up to 480GB) @ 1.5TBps / 350W, FP8 1.3 PFLOPS (only published compute figure) - [Intel GPU D-series](#intel-gpu-d-series-crescent-island)
- [Gaudi2](https://habana.ai/products/gaudi2/) somewhere between A100 and H100 theoretical TFLOPS-wise [spec](https://docs.habana.ai/en/latest/Gaudi_Overview/Gaudi_Architecture.html) - available on Intel cloud. AWS has the older Gaudi1 via [DL1 instances](https://aws.amazon.com/ec2/instance-types/dl1/). It's also available on-premises implementations via Supermicro and WiWynn.

Amazon:
- [Trainium3](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/platforms/arch/neuron-hardware/trainium3.html) - 671TFLOPS bf16 and 144GB HBM3e per chip - available on AWS since 2025-12
- [Trainium2](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/about-neuron/arch/neuron-hardware/trainium2.html) < H100 - available on AWS (works via PyTorch XLA)


Google:
- [TPU7x](https://docs.cloud.google.com/tpu/docs/tpu7x) (Ironwood) - 2307TFLOPS bf16 and 192GB HBM per chip, in 4-chip VMs up to a 9216-chip pod. Rented on GCP
- [TPU v6e](https://docs.cloud.google.com/tpu/docs/v6e) (Trillium) and [TPU v5p](https://docs.cloud.google.com/tpu/docs/v5p) - the previous two generations, both still offered


SambaNova:
- [SN40L](https://sambanova.ai/products/rdu-ai-chips) - fourth-generation RDU, 16 per SambaRack; inference-oriented rather than a training part
- [SN50](https://sambanova.ai/blog/introducing-the-sn50-rdu-purpose-built-for-agentic-inference) - fifth generation, announced Feb-2026, [orderable through Supermicro](https://sambanova.ai/blog/supermicro-will-build-and-sell-sambanova-powered-inference-systems) since 2026-11


### Cerebras on-premises clusters

[Cerebras](https://www.cerebras.ai/) cluster and systems based on WaferScale Engine (WSE).




### Cloud-only solutions

These can be only used via clouds:

Google [TPUs](https://cloud.google.com/tpu), [specs](https://docs.cloud.google.com/tpu/docs/system-architecture-tpu-vm) - lock-in, can't switch to another vendor like NVIDIA -> AMD. Google now also [lets customers deploy TPUs in their own data centers](https://blog.google/innovation-and-ai/infrastructure-and-cloud/global-network/tpu-8i-max-and-8tx/), which keeps the lock-in.

Recent architecture specs:
- [v7x](https://docs.cloud.google.com/tpu/docs/tpu7x)
- [v6e](https://docs.cloud.google.com/tpu/docs/v6e)
- [v5p](https://docs.cloud.google.com/tpu/docs/v5p)

Cerebras:
- [Cloud](https://www.cerebras.ai/cloud)



### New hardware startups

These are possible future competitors to the big boys.

They typically target inference.

- [Tenstorrent](https://tenstorrent.com), [Blackhole cards](https://tenstorrent.com/en/hardware/blackhole) and the 32-chip [Galaxy server](https://tenstorrent.com/en/hardware/galaxy). The "664 TFLOPS Block FP8" quoted for a p150 card is the rate of the matrix engine's fastest "math fidelity", one pass over the top mantissa bits. A full-precision bf16 matmul takes 4 passes, 166 TFLOPS, as tt-metal's [GEMM report](https://github.com/tenstorrent/tt-metal/blob/main/tech_reports/GEMM_FLOPS/GEMM_FLOPS.md) explains and measures. Each chip has 32GB of GDDR6 at 512GB/s. Tenstorrent sells Blackhole mainly in Galaxy servers, and quotes 23 PFLOPS "Block FP8" for the 32 chips, against the 15.8 PFLOPS of dense FP8 of an 8x H100 node and the 36 PFLOPS of an 8x B200 node. At full bf16 precision a Galaxy runs at a quarter of that rate, about 5.8 PFLOPS, against those nodes' 7.9 and 18 PFLOPS of dense bf16. Its 1TB of GDDR6 runs at 16TB/s in all, against the 26.8TB/s of an 8x H100 node's 640GB of HBM3.
- [d-Matrix](https://www.d-matrix.ai), [specs](https://www.d-matrix.ai/product/)


### How to get the best price

Remember that the advertised prices are almost always open to negotiations as long as you're willing to buy/rent in bulk or if renting for a 1-3 years. What you will discover is that the actual price that you end up paying could be many times less than the advertised "public" price. Some cloud providers already include the discount as you choose a longer commitment on their website, but it's always the best to negotiate directly with their sales team. In addition or instead of a $$-discount you could be offered some useful features/upgrades for free.

If your company has venture capital investors - it could help a lot to mention that, as then the cloud provider knows you are likely to buy more compute down the road and more likely to discount more.

Tier 2 clouds are likely to give better prices than Tier 1. Tier 1 as of 2026-08 is AWS, OCI, Azure and GCP.

For the baseline prices it should be easy to find a few good sites that provide an up-to-date public price comparisons across clouds - just search for something like [cloud GPU pricing comparison](https://www.google.com/search?q=cloud+gpu+pricing+comparison). Some good starting points: 
- Direct rent: [vast.ai](https://cloud.vast.ai/create/), [gpulist.ai](https://gpulist.ai).
- Price aggregators:
   * Global (USD): [Lantern Works](https://thelanternworks.com/gpu/price-comparison/), [FastGPU](https://fastgpu.co/price-index) (live hourly rates and CC BY 4.0 daily fixings across 69 clouds)
   * India (INR): [GPU Desk](https://gpudesk.in/)

If you're a researcher or an early startup, free and funded routes (national allocations, research credits, startup programmes) can beat any discount. [ComputeFinder](https://computefinder.net/free-compute) lists free and funded compute programmes with eligibility and links to the official pages. Before you apply, read the terms as carefully as the eligibility. Free and funded routes often come with publication or open-results requirements, and the data and IP terms, reporting obligations and credit expiry all vary. Check what you would owe in return before you commit work to it.

When shopping for a solution please remember that it's not enough to rent the most powerful accelerator. You also need fast [intra-node](../../network/README.md#intra-node-networking) and [inter-node](../../network/README.md#inter-node-networking) connectivity and sufficiently fast [storage](../../storage) - without which the expensive accelerators will idle waiting for data to arrive and you could be wasting a lot money and losing time.



## Accelerators in detail

### NVIDIA

Abbreviations:

- CUDA: Compute Unified Device Architecture (proprietary to NVIDIA)

NVIDIA-specific key GPU characteristics:
- CUDA Cores - similar to CPU cores, but unlike CPUs that typically have 10-100 powerful cores, CUDA Cores are weaker and come in thousands and allow to perform massive general purpose computations (parallelization). Like CPU cores CUDA Cores perform a single operation in each clock cycle.
- Tensor Cores - special compute units that are designed specifically to perform fast multiplication and addition operations like matrix multiplication. These perform multiple operations in each clock cycle. They can execute extremely fast computations on low or mixed precision data types with some loss (fp16, bf16, tf32, fp8, etc.). These cores are specifically designed for ML workloads.
- Streaming Multiprocessors (SM) are clusters of CUDA Cores, Tensor Cores and other components.

For example, A100-80GB has:

- 6912 CUDA Cores
- 432 Tensor Cores (Gen 3)
- 108 Streaming Multiprocessors (SM)

H100 has:

- 16896 FP32 CUDA Cores
- 528 Tensor Cores (Gen 4)
- 132 Streaming Multiprocessors (SM)


### AMD

AMD-specific key GPU characteristics:
- Stream Processors - are similar in functionality to CUDA Cores - that is these are the parallel computation units. But they aren't the same, so one can't compare 2 GPUs by just comparing the number of CUDA Cores vs the number of Stream Processors.
- Compute Units - are clusters of Stream Processors and other components

for example, AMD MI250 has:
- 13,312 Stream Processors
- 208 Compute Units

[AMD's table comparing its high-end GPUs](https://rocm.docs.amd.com/en/latest/reference/gpu-specs.html)

### Intel Gaudi

[Architecture](https://docs.habana.ai/en/latest/Gaudi_Overview/Gaudi_Architecture.html)

- 24x 100 Gigabit Ethernet (RoCEv2) integrated on chip - 21 of which are used for intra-node and 3 for inter-node (so `21*8=168` cards for intra-node (~263GBps per Gaudi chip), and `3*8=24` cards for inter-node (2.4Tbps between nodes)
- 96GiB HBM2E memory on board w/2.45TBps bandwidth per chip, for a total of 768GiB per node

A server/node is built from 8 Gaudi accelerators, which can then be expanded with racks of those servers.

There are no official TFLOPS information published (and from talking to an Intel representative they have no intention to publish any.) They publish the [following benchmarks](https://www.intel.com/content/www/us/en/developer/platform/gaudi/model-performance.html) but I'm not sure how these can be used to compare this compute to other providers.

Comparison: supposedly Gaudi2 competes with NVIDIA H100

On what comes after Gaudi: Falcon Shores was to replace it and was canceled. Gaudi3 remains Intel's current training-class accelerator. The announced next data-center GPU is the [Intel GPU D-series (Crescent Island)](#intel-gpu-d-series-crescent-island).

### Intel GPU D-series (Crescent Island)

The Intel GPU D-series, code-named Crescent Island, is Intel's inference-oriented Xe3P data-center accelerator; the first product is the **Intel GPU D270**, launched at OCP 2026 (2026-10-12) with customer sampling in H2-2026. It is an inference-only part - Intel removed the 3D-graphics and ray-tracing hardware - built from 32 Xe3P cores, 256 XMX matrix engines and 32MB of unified L2.

Its defining choice is LPDDR5X instead of HBM: Intel's own PCIe card ships with 160GB, and ODM partners can build cards up to 480GB, at 1.5TBps of bandwidth (a 1280-bit bus running LPDDR5X at 9.6Gbps) - trading HBM-class bandwidth for large capacity and lower cost, aimed at memory-bound inference (Intel cites up to ~300B params on one card and 1T+ params across an 8-GPU server). It is a 350W air-cooled PCIe 5.0 x16 card.

The Xe3P XMX engines natively support the full precision ladder - FP64, FP32, TF32, FP16, BF16, dual-format FP8, FP4, the OCP MX formats (MXFP4/MXFP8) and int8/int4 - but as of launch the only compute figure Intel has published is **1.3 PFLOPS of dense FP8**; it has given no official rates for the other formats, which stay unquantified in the tables (see note 30 in the [TFLOPS table](#tflops-comparison-table)). [Intel newsroom](https://www.intel.com/content/www/us/en/newsroom/news/artificial-intelligence/intel-accelerates-open-infrastructure-agentic-ai-era.html), [Intel GPU D270 product page](https://www.intel.com/content/www/us/en/products/details/discrete-gpus/data-center-gpu/d-series.html), [OCP announcement](https://newsroom.intel.com/artificial-intelligence/intel-to-expand-ai-accelerator-portfolio-with-new-gpu), [Hot Chips 2026](https://newsroom.intel.com/client-computing/intel-outlines-architectures-for-agentic-ai-at-hot-chips-2026)






### AWS Trainium

AWS-specific vocabulary:
- NeuronCore - the compute unit. A Trainium2 chip holds "eight NeuronCore-V3 cores"
- NeuronLink - the chip-to-chip interconnect. Trainium2 uses "NeuronLink-v3 for chip-to-chip interconnect provides 1.28 TB/sec bandwidth per chip"
- CC-Cores - dedicated collective-communication engines; "16 CC-Cores orchestrate collective communication among Trainium2 chips within and across instances"

A `trn2.48xlarge` instance holds 16 Trainium2 chips, and an UltraServer extends NeuronLink across "64 Trainium2 chips across four Trn2 instances". Memory pooling spans "Up to 64 chips", against 16 for the previous generation.

You program it through the Neuron SDK, with PyTorch via PyTorch XLA or the native [TorchNeuron](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/torch/about-pytorch-neuron.html) backend (beta, AWS's recommended path for new work), rather than CUDA, which is the main porting cost. AWS publishes no per-link rate or link count, only the 1.28TBps aggregate, so peer-to-peer bandwidth can't be derived - see [the intra-node tables](../../network/README.md#all-to-all-bandwidth).

Specs: [Trainium2](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/about-neuron/arch/neuron-hardware/trainium2.html), [Trn2 instances](https://aws.amazon.com/ec2/instance-types/trn2/).

### Google TPU

TPU-specific vocabulary:
- TensorCore and SparseCore - the compute units. A TPU7x chip has "2 TensorCores and 4 SparseCores", split across two chiplets joined by a die-to-die interface
- ICI (inter-chip interconnect) - the scale-up fabric, a 3D torus where each chip has "a direct connection to the nearest neighboring chips in 3 dimensions"
- slice, cube, pod - the units of allocation; a slice is "a collection of chips all located inside the same TPU Pod connected by high-speed inter-chip interconnects (ICI)"

TPU7x (Ironwood) per chip: 192GB HBM at "approximately 7.37 TB/s", 2307TFLOPS bf16 and 4614TFLOPS fp8, and a "Bidirectional inter-chip interconnect (ICI) bandwidth per chip (GBps)" of 1200. The torus carries "bi-directional bandwidth of 200 GBps per axis", which is consistent with 1200 total across six neighbors. A VM is always 4 chips, and a pod reaches "a 9,216-chip footprint".

The catch isn't performance, it is lock-in: TPUs come only from Google, on GCP or in your own data center. [TorchTPU](https://pytorch.org/blog/introducing-torchtpu/) runs PyTorch on them natively, compiling through XLA, but custom CUDA kernels don't move over.

Specs: [TPU7x](https://docs.cloud.google.com/tpu/docs/tpu7x), [TPU system architecture](https://docs.cloud.google.com/tpu/docs/system-architecture-tpu-vm).

### Huawei Ascend

The one vendor here that most readers can't buy from, and the one with the least accessible documentation - but it ships at scale, so it belongs for context if nothing else.

Huawei-specific vocabulary:
- Ascend - the accelerator line; Atlas - the servers and rack-scale SuperPoDs built from them
- UB Link (UnifiedBus) - the scale-up interconnect, Huawei's answer to [NVLink](../../network/README.md#nvlink) and [UALink](../../network/README.md#ultra-accelerator-link-ualink)
- HiF8 - Huawei's own 8-bit float format, quoted alongside the OCP `mxFP8` standard rather than instead of it
- CANN - the compute architecture and toolchain, with MindSpore as the first-party framework and PyTorch/TensorFlow adaptation layers alongside it

As of 2026-08 Huawei's Chinese pages carry the full specification table where the English ones carry almost nothing, so use those. For the Atlas 950 SuperPoD the Chinese page gives up to 1024 Ascend 950DT accelerators, on-chip memory of up to 1024 x 96GB at a bandwidth of up to 4.0TBps, AI compute of up to 1EFLOPS mxFP8/FP8/HiF8 and 2EFLOPS mxFP4, and a per-cabinet total interconnect bandwidth of up to 64 x 1.68TBps bidirectional.

Divided out over the 1024 accelerators, that is roughly 977TFLOPS mxFP8 and 1953TFLOPS mxFP4 per Ascend 950DT, with 96GB at 4.0TBps and 840GBps of unidirectional [UB Link](../../network/README.md#ub-link-unifiedbus) scale-up bandwidth each - which would place it just below NVLink 5. Unlike the English page, this division is safe rather than inferred: the accelerator count is stated, and it cross-checks twice over - 1024 accelerators across the stated 16 compute cabinets is 64 per cabinet exactly as the bandwidth line says, and 1024 x 1.68TBps is the 1.72PBps total the same page claims.

Two things to be careful about. The TFLOPS and memory comparison-table rows for Ascend 950DT use the **64-card** Atlas 950 SuperPoD product-spec table on the English Ascend Community page (`114.1 / 58.8 / 31.1` PFLOPS @ mxFP4 / mxFP8-HiF8 / FP16-BF16, and `64 × 96GB` on-chip memory at 4.0TBps) - divided per accelerator - not the 1024-card SuperPoD totals on the Chinese page (~1953 / 977 mxFP4/mxFP8, no bf16). The two configurations are not simply the same part scaled; don't mix figures between them. Memory type is `?` in the table because Huawei publishes "On-chip Memory" / 片上内存 without an HBM generation. And `HiF8` is quoted alongside `mxFP8` as one published rate, so the `fp8` column carries that pair - HiF8 itself is tapered-precision ([arxiv:2409.16626](https://arxiv.org/abs/2409.16626)), not an OCP `E4M3`/`E5M2`, and the chapter's dtype decoder does not apply to it.

Specs: [Ascend Community](https://www.hiascend.com/en). Be aware that both Huawei sites are JavaScript applications that serve only a page shell to a plain downloader - `e.huawei.com` returns 255KB of HTML containing not one occurrence of `PFLOPS`, `TB/s` or even `Ascend`. The Ascend Community site happens to inline enough text to read the Atlas 950 spec off; the product pages do not. So these figures are harder to confirm than any other vendor's here, and a second-hand UB Link or Ascend number should be treated as unverified until traced back to Huawei.

### Cerebras

The outlier in approach: rather than connecting many chips, put the whole cluster on one wafer. WSE-3 measures "46,225 mm2 and containing 4 trillion transistors", delivers compute through "900,000 AI-optimized cores", and is rated at "125 petaflops of AI compute".

Wafer-scale trades a familiar problem for an unfamiliar one. There is no intra-node fabric to benchmark and no model-parallel partitioning across accelerators, because it is one device - but you also can't buy 8 of them in a node the way the rest of this chapter assumes, and the software stack is entirely its own. Yield is handled architecturally rather than avoided, "with redundant compute cores, redundant routing, and a fail-in-place architecture".

On-chip SRAM capacity and memory bandwidth are not published on the chip page despite a heading promising them, so the two figures that matter most for a training workload have to come from the datasheet.

Specs: [Cerebras WSE](https://www.cerebras.ai/chip).

### SambaNova

Inference-first, and explicitly so - the vocabulary and the product line are both organized around serving rather than training.

SambaNova-specific vocabulary:
- RDU (Reconfigurable Dataflow Unit) - the accelerator. The "fourth-generation RDU SN40" and "fifth-generation SN50" are the current parts
- Dataflow architecture - the execution model, reconfiguring the chip around a model's graph instead of dispatching kernels
- SambaRack - the rack; "The combination of 16 SN40L RDUs creates a single, high-performance rack"
- three-tier memory - HBM plus large-capacity memory plus SRAM, so that "Models residing in HBM and SRAM can be hot swapped in milliseconds"

SN50 was announced in February 2026 as the fifth generation and can be [ordered through Supermicro](https://sambanova.ai/blog/supermicro-will-build-and-sell-sambanova-powered-inference-systems) since 2026-11. A SambaRack SN50 combines 16 chips for "five times more compute per accelerator and four times more network bandwidth", scales "up to 256 chips across multiple racks", and targets models "up to 10 trillion parameters in size" at context lengths "up to 10 million tokens".

The three-tier memory and millisecond model swapping are the genuinely different idea here - it is aimed at serving many models from one machine, which is a different problem from the one the rest of this chapter optimises for. Don't read SambaNova's throughput comparisons against B200 as training numbers; they are agentic-inference numbers.

Specs: [RDU AI chips](https://sambanova.ai/products/rdu-ai-chips), [SambaRack](https://sambanova.ai/products/sambarack).

## API

Which software is needed to deploy the high end accelerators?


### NVIDIA

NVIDIA GPUs run on [CUDA](https://developer.nvidia.com/cuda/toolkit)

### AMD

AMD GPUs run on [ROCm](https://www.amd.com/en/products/software/rocm.html) - note that PyTorch intentionally reuses the same `torch.cuda` Python API on ROCm, so many programs that only use PyTorch APIs can run unchanged on supported AMD GPUs such as MI250 and MI300X! Software that includes custom CUDA or PTX code, NVIDIA-specific libraries, or unsupported operations may still need porting or replacement and validation.

### Intel Gaudi

The API is via [Intel Gaudi software](https://docs.habana.ai/en/latest/) (formerly SynapseAI), which supports PyTorch, [DeepSpeed](https://github.com/deepspeedai/DeepSpeed), and vLLM through the [vllm-gaudi](https://github.com/vllm-project/vllm-gaudi) plugin. [HF Optimum Habana](https://github.com/huggingface/optimum-habana) is no longer officially supported since 2026-10-31.







## Apples-to-apples Comparison

It's very difficult to compare specs of different offerings since marketing tricks get deployed pretty much by all competitors so that one can't compare 2 sets of specs and know the actual difference.

- [MLPerf via MLCommons](https://mlcommons.org/) publishes various hardware benchmarks that measure training, inference, storage and other tasks' performance. The round numbers advance a few times a year, so head to the suite pages rather than a pinned version - [training](https://mlcommons.org/benchmarks/training/) and [inference: datacenter](https://mlcommons.org/benchmarks/inference-datacenter/) each show the latest results.

   Except I have no idea how to make use of it - it's close to impossible to make sense of or control the view. This is a great intention lost in over-engineering and not thinking about how the user will benefit from it, IMHO. For example, I don't care about CV data, I only want to quickly see the LLM rows, but I can't do it. And then the comparisons are still not apples to apples so how can you possibly make sense of which hardware is better I don't know.
