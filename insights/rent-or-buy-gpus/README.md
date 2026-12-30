# Renting GPUs, Buying Them, or Paying per Token

Training or serving a model takes GPUs, and there are three ways to get them: rent them, buy them, or pay a provider per token and let it run the GPUs. Which one is cheapest depends mostly on how busy you'd keep the GPUs and for how long you'd need them. Owning pays off when you can keep them busy for years, while renting on demand or paying per token suits work that comes and goes.

This chapter covers what each choice really costs, including what the price quote leaves out, and how to calculate the break-even point for your own workload.

The two common, but quite distinct, use cases are:

1. [Small scale](#small-scale-1-2-gpus): one or two GPUs for development, fine-tuning or inference, in a workstation or a box on a desk.
2. [Large scale](#large-scale-8-gpu-servers-and-up): 8-GPU and larger high-end GPU servers and clusters in a datacenter.

You can also do without GPUs of your own:

- **Inference:** [pay a provider per token](#inference-owning-gpus-or-paying-per-token).
- **Training:** [drive a provider's GPUs from your own training loop](#training-your-loop-a-providers-gpus), paying per token or for GPU time.

## Small scale: 1-2 GPUs

One or two GPUs don't need a datacenter: a PCIe card with its own fans goes into an ordinary workstation, with no server to buy, no rack and no special cooling. Whether the card cools itself is what matters:

- **Cards with their own fans** run in a tower: workstation cards, some inference cards and consumer cards. Consumer cards are the obvious choice for models that fit in their memory, but this book is about high-end GPUs, so they aren't covered here.
- **Passive cards** have only a heatsink and need a server chassis whose fans push air through them: e.g. A100 80GB PCIe, H100 NVL, L40S, RTX PRO 6000 Server Edition, MI350P.
  - **To run a passive card in a desktop,** you can replace its heatsink with a water block. [I did this with an A100 80GB PCIe](https://stasosphere.com/entrepreneur-being/262-getting-nvidia-a100-80gb-pcie-to-work-on-a-consumer-motherboard-with-custom-water-cooling/): PC fans couldn't keep it cool, but with water cooling it stayed at about 30°C under load. Buy a block made for that exact card: one for the A100 40GB doesn't fit the 80GB version. My motherboard also needed BIOS changes and a second GPU for the monitor.

A few examples of cards that can run in a desktop computer and aren't consumer cards:

- [NVIDIA RTX PRO 6000 Blackwell](https://www.nvidia.com/en-us/products/workstations/professional-desktop-gpus/rtx-pro-6000/): 96GB
- [NVIDIA RTX PRO 5000 Blackwell](https://www.nvidia.com/en-eu/products/workstations/professional-desktop-gpus/rtx-pro-5000/): 48GB or 72GB

Some desktop computers come with a GPU built in, for example AMD's [Ryzen AI Halo](https://www.amd.com/en/products/processors/desktops/ryzen/ryzen-ai-halo/ryzen-ai-max-plus-395.html) and NVIDIA's [Blackwell DGX Spark](https://www.nvidia.com/en-us/products/workstations/dgx-spark/) and [Blackwell DGX Station](https://www.nvidia.com/en-us/products/workstations/dgx-station/), but I'd question buying the DGX Station due to its insane price tag for a single gpu.

Before you buy:

- **Compare [memory bandwidth](../../compute/accelerator/README.md#accelerator-memory-size-and-speed), not only memory size.** The size decides which models fit, and the bandwidth limits how fast they run, in both training and inference. So check which type of memory you're paying for:
  - **HBM,** used in datacenter GPUs, is the fastest: for example, 7.1TBps in Blackwell DGX Station's GPU.
  - **GDDR,** used in workstation cards, is slower: for example, 1.8TBps in RTX PRO 6000.
  - **LPDDR5,** the ordinary memory that some desktop computers share between the CPU and the GPU, is much slower than HBM: for example, 0.27TBps in Blackwell DGX Spark. It can hold a large model, but runs it slowly.
  - **Some hardware mixes them and advertises the total.** For example, Blackwell DGX Station has 748GB, but only 252GB of it is HBM. The rest is LPDDR5X at 0.40TBps, 18x slower.
- **To develop code requiring 4+ GPUs on 1-2 GPUs,** split them, if they support it, with [MIG](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/supported-gpus.html) (Multi-Instance GPU) on NVIDIA or [partitioning](https://rocm.docs.amd.com/projects/amdsmi/en/develop/conceptual/partition.html) on AMD Instinct: each part acts as a separate, smaller GPU, so you can try various kinds of [model parallelism](../../training/model-parallelism/README.md) across them. See [Emulating multiple GPUs with a single GPU](../../training/emulate-multi-node.md#emulating-multiple-gpus-with-a-single-gpu).

### Running it at home or in an office

- **Power:** you pay for more than what the GPU draws:
  - **The rest of the computer:** the CPU, memory, drives and fans, plus what the power supply loses as heat. A plug-in power meter at the outlet shows the total.
  - **Air conditioning,** when the room needs it to remove that heat.
  - **What it adds up to:** each kW drawn around the clock is 8,760kWh a year, about $1,750 at an example 20¢/kWh, assuming 24/7 full GPU utilization, which is almost never the case. For the real rate, check your electricity provider's prices, not your current bill: the price per kWh often goes up with high consumption.
- **The outlet:** a powerful computer may require a special high-amp outlet. To check, multiply the outlet's volts by its amps to get the watts it can give. In the US, a load that runs for 3 hours or more [may use only 80% of that](https://electricalflux.com/learn-components/how-many-watts-15-amp-20-amp-breaker):
  - **A regular US 15A outlet:** 120V x 15A = 1,800W, or 1,440W for long runs.
  - **A US 20A outlet:** 120V x 20A = 2,400W, or 1,920W for long runs.

    For example, NVIDIA requires a 20A circuit for a Blackwell DGX Station. Its power supply delivers up to 1,600W, and at about 89% efficiency takes 1,600W / 0.89 = 1,800W from the outlet. It also works from a regular 15A outlet:

    - **The 15A outlet itself doesn't slow it down:** the computer has [a fixed 1,600W budget](https://docs.nvidia.com/dgx/dgx-station-development-guide/latest/dynamic-power-sloshing.html), whatever the outlet.
    - **Many loads need less than that:** in a 75-minute GPU stress test the CPU and GPU [drew about 1,080W together, with the GPU's clock steady at 2.07GHz](https://www.storagereview.com/review/msi-xpertstation-ws300-thermals-why-a-1300w-gb300-does-not-throttle-on-a-desk).
    - **The breaker can trip near full power:** with a second GPU card, one owner [calculated peaks of 15.0-15.6A](https://al-engr.com/gb300-rtx6000-120v-power.html) for the computer alone. You'll likely have other things plugged into the same breaker, as it usually feeds several outlets, and they leave less for the computer: if they draw 400W, a 15A breaker has 1,440W - 400W = 1,040W left for long runs. A dedicated circuit avoids this.
    - **Low voltage can slow it down:** below 115V the power supply [delivers only 1,300W](https://www.storagereview.com/review/msi-xpertstation-ws300-review-748gb-of-coherent-memory-and-20-petaflops-on-a-desk). A long cable or other devices on the same circuit can lower a 120V outlet that far.
  - **A regular outlet in most of the EU:** 230V x 16A = 3,680W, about twice the US 15A outlet, so it's enough for the DGX Station's 1,800W.
  - **Inside the computer,** the card also needs the right power cables: see [Supplying power to your own cards](../../compute/accelerator/README.md#supplying-power-to-your-own-cards).
- **Heat:** the computer heats the room like a space heater, as all the power it draws turns into heat. For example, a 4-card workstation that draws [over 1,300W](https://www.theregister.com/on-prem/2025/11/27/blackhole-quietbox-tenstorrents-ai-workstation-reviewed/2113269) gives off nearly as much heat as a typical 1,500W space heater, for as long as it's working. A small room will quickly get too hot to work in without ventilation or air conditioning. To size the air conditioner, count about 3,400 BTU/h for each 1,000W.
- **Noise:** it varies a lot between machines. For example, a Blackwell DGX Spark at full GPU load is a quiet 29dB at the user's seat, but a server with high-speed fans is too loud to work next to. A loud machine may require a dedicated noise-insulated room, which then needs its own cooling, as the insulation also keeps the heat in.
- **Used cards:** a used card may have problems. Ideally you'd stress test it before buying, but that's often not possible. It's also likely to have no warranty, so you couldn't RMA it, i.e. send it back to the manufacturer for a repair or a replacement. So prefer a seller who accepts returns, and test the card as soon as it arrives. Include a memory test, such as `memtest_vulkan`, as a card [can pass a graphics stress test and still have failing memory](https://wccftech.com/used-rtx-4090-furmark-trap-memtest-vulkan/).

Against renting, weigh the purchase and these running costs against the hours you'd pay for a rented GPU with as much memory and speed.

## Large scale: 8-GPU servers and up

At this scale you pay for much more than the GPUs:

- **A server** is the computer that the GPUs, usually 8, are installed in: the board they plug into, CPUs, memory, drives, network cards, power supplies and cooling. It can be bought with the GPUs or without them.
- **A rack** is the cabinet that servers are mounted in, together with network switches and power distribution. Some systems are sold as a whole rack, GPUs included.
- **A cluster** is many servers, in one or more racks, connected by a [fast network](../../network/README.md#inter-node-networking) and sharing storage.

### SXM and OAM GPUs require an expensive server

The fastest datacenter GPUs aren't PCIe cards but modules: SXM from NVIDIA, and OAM, an open standard used by AMD and Intel, among others. They can't go into an ordinary computer motherboard. They plug into a board that holds 4 or 8 of them, and require a server built around that board. When you work out the price:

- **A cluster costs more than its servers.** For example, in August 2025 one of the largest cloud companies would pay [about a third more on top of each 8x H100 server](https://newsletter.semianalysis.com/p/h100-vs-gb200-nvl72-training-benchmarks), GPUs included, for the network, storage and other items: $1 for every $3 spent on servers. Smaller buyers paid more, both for the servers and for the rest.
- **A denser system can cost more per GPU.** In the same comparison, a GB200 NVL72, a rack of 72 GPUs sold as one system, cost 1.6-1.7x as much per GPU as the H100 server, with network and storage included in both.
- **The price of a new server can go up,** for example when [memory gets more expensive](https://newsletter.semianalysis.com/p/the-great-gpu-shortage-rental-capacity), so work from a current quote.

What a server needs:

- **Power:** it tends to grow with each generation. For example, a [DGX H100](https://docs.nvidia.com/dgx/dgxh100-user-guide/introduction-to-dgxh100.html) draws up to 10.2kW and a [DGX B300](https://docs.nvidia.com/dgx/dgxb300-user-guide/introduction-to-dgxb300.html) 15kW, both at 200-240V.
- **A rack that can take it:** check the rack's power, height and weight limits. In a 2026 survey of datacenters, [the most common rack density was 4-5kW](https://uptimeinstitute.com/uptime_assets/77a6191bef6c85cb4ac9bfb169ddc313cae517030b48709697b1f80bc10edc90-uptime-institute-global-data-center-survey-results-2026.pdf), less than either of these servers needs. For example, a DGX B300 weighs 168kg and takes 10U, or 44cm, of rack height: a U (rack unit) is 4.45cm, and a typical rack has 42U.
- **Cooling:** some 8-GPU servers are air-cooled, others need liquid cooling. Air cooling [becomes impractical above about 50kW per rack](https://www.datacenterknowledge.com/ai-data-centers/ai-rack-density-s-real-limits-power-cooling-failure-risk), and denser systems are liquid-cooled, for example the [120kW](https://newsletter.semianalysis.com/p/datacenter-anatomy-part-2-cooling-systems) GB200 NVL72 from NVIDIA and the [245kW](https://www.hpe.com/us/en/collaterals/collateral.a50014674enw.html) Helios from AMD.

**Used servers and racks without GPUs** can cost much less than new ones, especially those made for older GPUs. You then buy the GPUs separately, and older ones are likely to cost less too, as owners often want to get rid of their older hardware to replace it with newer. Before you buy:

- **Check that the server takes the GPUs you plan to put in it.** For example, a server built for SXM GPUs can't take OAM ones, and one built for A100 SXM GPUs can't take H100 ones.
- **Check the power, rack and cooling** it needs, same as for a new one.
- **Ask about the warranty and returns:** as with [used GPUs](#running-it-at-home-or-in-an-office), there may be none. Stress test the server and the GPUs as soon as they arrive.
- **Compare the cost of the work, not only the price:** older GPUs need more hours, and so more power, for the same job. See [Getting stuck with an older generation](#getting-stuck-with-an-older-generation).
- **Compare current offers,** as prices don't only fall with age: for example, a used 8x A100 server with its GPUs, a 2020 design, [sold in September 2026](https://certifiedstrategic.com/insights/used-gpu-resale-prices-australia-2026) for less than half its price of two years earlier, but for a fifth more than one year earlier.

### What owning costs besides the hardware

Work out each of these for your own setup. The rates are examples, and the electricity, colocation and staff rows are for one 8x B300 server that draws up to 15kW:

| Cost                                                                                                 | What it depends on                                                                                                | Example                                                                                                                                                                     |
| :--------------------------------------------------------------------------------------------------- | :---------------------------------------------------------------------------------------------------------------- | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Network and storage                                                                                  | how many servers there are, how fast they're connected, how much data you keep                                    | about a third on top of the server's price in the [example above](#sxm-and-oam-gpus-require-an-expensive-server)                                                            |
| Electricity                                                                                          | the [power drawn](../../compute/accelerator/README.md#power-consumption) and the local rate                       | ~131,000kWh/year at full draw: ~$13.1k at [10¢/kWh](https://www.eia.gov/electricity/monthly/epm_table_grapher.php?t=epmt_5_6_a)                                             |
| Cooling and power losses                                                                             | how efficient the datacenter is                                                                                   | [about +60% on the electricity at an average site, +10-15% at the largest cloud companies](https://newsletter.semianalysis.com/p/datacenter-anatomy-part-2-cooling-systems) |
| Colocation (rented datacenter space and power)                                                       | the power you reserve                                                                                             | ~$36k/year at $200 per kW per month                                                                                                                                         |
| Software, if licensed                                                                                | the license terms                                                                                                 | NVIDIA AI Enterprise is licensed per GPU, per year                                                                                                                          |
| [Spare servers](../../training/fault-tolerance/README.md#always-plan-to-have-more-nodes-than-needed) | how much downtime you can accept                                                                                  | 5-10% of the servers                                                                                                                                                        |
| Staff                                                                                                | how many hours of work the servers need, for both the software (system administration) and the hardware (repairs) | ~$20k/year: 10 hours of administration a month at $150 per hour, and 6 hours of repairs a year at $250 per hour                                                             |

PUE (power usage effectiveness) is the datacenter's total power divided by the power its computing equipment draws: a PUE of 1.6 is the +60% in the cooling row.

And the costs that are easy to miss:

- **Reserved power is paid whether used or not:** colocation charges a fixed monthly commitment for it. Ask whether electricity and cooling are included or billed on top.
- **Months can pass before the first job,** or years when datacenter space is scarce: in mid-2026, for example, [most new North American leases were for space due in 2028](https://www.jll.com/en-us/insights/market-dynamics/north-america-data-centers). The servers also have to be built, [burned in](../how-to-choose-cloud-provider.md#accelerators-need-to-be-burned-in), i.e. stress-tested to catch early failures, delivered and installed.
- **Hardware breaks, and you fix it.** Among new GPUs, [as many as 10% can fail early on](../../training/fault-tolerance/README.md#preferring-fixed-accelerator-allocations-to-dynamic-ones), and more fail later. The optical modules that connect the network's fiber cables are [expensive and fail often](https://newsletter.semianalysis.com/p/ai-neocloud-playbook-and-anatomy) too.
- **Hiring:** qualified datacenter staff are hard to find. [System administrators](../how-to-choose-cloud-provider.md#system-administration) are expensive, and good ones who know ML workloads are hard to find too.
- **The resale price is unknown:** a used GPU is worth [what it can still earn in rent](https://www.silicondata.com/blog/gpu-rents-outrun-forward-curve-h100-b200), which goes up and down. Check that buying still pays if you get nothing back.

### What renting costs

Rent is quoted per instance or per GPU-hour, on demand or for a term; divide an instance's rate by its GPUs to compare. A term contract commits you to paying for every hour of the term, or to a minimum spend, whether you use the GPUs or not. For current prices, google the GPU's name with "price per hour", e.g. "B300 price per hour".

- **Rents swing both ways,** so a long contract at a fixed rate can end up well above or below the market. For example, one H100 rent index [fell by more than half from late 2023 to October 2025](https://gpu-index.semianalysis.com/), and another [rose 57%](https://www.silicondata.com/blog/gpu-rents-outrun-forward-curve-h100-b200) in the year to late November 2026.
- **A long contract can leave you with an older GPU generation,** as you keep the same GPUs until it ends. Before you sign, negotiate [the move to newer GPUs](../how-to-choose-cloud-provider.md#next-generation-accelerator-migration), and expect to pay extra for it. With short rentals you can switch when each one ends.
- **List prices are where bargaining starts:** see [How to get the best price](../../compute/accelerator/README.md#how-to-get-the-best-price).
- **The rent isn't the whole cost:** [support](../how-to-choose-cloud-provider.md#must-have-paid-support-included) can be billed on top, for example as a percentage of the bill, and you pay for the hours lost to failures. In one model of a large training run, failures [added 6% to the cost at the best providers and 21% at weaker ones](https://newsletter.semianalysis.com/p/how-much-do-gpu-clusters-really-cost). An owned cluster loses time to failures too.

### When buying pays

The owned cost per GPU-hour is the purchase plus the running costs over the years you keep the hardware, divided by the number of GPUs and the hours in those years. An example with round numbers for 8-GPU servers bought for $400,000 each, to be replaced with your own quotes:

| Per GPU-hour                                             | 1 server<br>(8 GPUs) | 64 servers<br>(512 GPUs) |
| :------------------------------------------------------- | -------------------: | -----------------------: |
| The price, spread over 5 years                           |                $1.14 |                    $1.14 |
| Spare servers, 5% of the price                           |                $0.06 |                    $0.06 |
| Power at full draw (15kW per server), PUE 1.5, $0.10/kWh |                $0.28 |                    $0.28 |
| Colocation at $200 per kW per month                      |                $0.51 |                    $0.51 |
| System administration at $150 per hour                   |                $0.26 |                    $0.03 |
| Hardware repairs at $250 per hour                        |                $0.02 |                    $0.02 |
| **Total**                                                |            **$2.27** |                **$2.05** |

Rows are rounded; the total is their unrounded sum. The example pays for power separately; some colocation fees already include it.

- **System administration** is 10 hours a month for one server and 80 for 64, as identical servers are managed together.
- **Hardware repairs** are 6 hours each, about one a year for every 7 GPUs, and can be done by the datacenter's technicians.

At some point hiring a full-time engineer is likely to be more cost-effective than paying per hour. For example, at $150 per hour, a $200,000 a year engineer costs less once you need more than about 110 hours a month.

- **Against on-demand rent,** which stops when you release the GPUs, owning is cheaper once the GPUs are busy more than the owned cost divided by the rent: at an example $8 per GPU-hour, 28% of the time for one server and 26% for 64.
- **Against a term contract,** which is paid when idle just like owned hardware, compare the prices: at an example $6 per GPU-hour for a 1-year term, owning costs 38% of renting for one server and 34% for 64 - but only if you keep the servers for 5 years, not one.
- **When you can't name the next 12 months of work,** renting is the safer default.
- **[comma.ai](https://blog.comma.ai/datacenter/)** estimates its own datacenter cost a fifth or less of what the same work would have cost in the cloud; it cools with outside air and is run by a couple of engineers and technicians.

Sustained use favours buying, but the actual break-even depends on the quote and how long you keep the hardware.

### Getting stuck with an older generation

The GPUs you buy stay the same for the years you own them, while faster ones keep coming out:

- **A new generation is faster at the data types you already use,** though training usually speeds up by less than the [peak TFLOPS](../../compute/accelerator/README.md#tflops-comparison-table) do. [When Is It Worth Upgrading GPUs?](../when-to-upgrade-gpus/README.md) shows how to measure it for your own workload.
- **It often adds a more efficient data type,** which older GPUs can't use. For example, NVIDIA's H100 added fp8, which the A100 before it lacks, and AMD's MI355X added fp4, which the MI325X before it lacks. That can speed training up again, if your model trains well in it and your software supports it. See [ML dtype progression](../../training/dtype.md#ml-dtype-progression).
- **Before you buy, compare the cost of a training run, not of a GPU-hour.** If the same run takes half as many GPU-hours on a newer GPU, renting that one is cheaper at anything below twice the owned cost: $4.10 per GPU-hour you use, against the $2.05 of the [example's](#when-buying-pays) 64 servers, even if the owned GPUs are never idle.
- **After you buy, the price is already spent.** Weigh the new rent against the running costs you'd stop paying and what the server would sell for.
- **Count the years you'll really keep the GPUs.** Replaced after 3 years instead of 5, the $2.05 of the example's 64 servers becomes $2.85, before resale.

## Inference: owning GPUs or paying per token

An inference provider runs the GPUs and charges per million tokens read and written. Most of what owned GPUs cost goes on whether they work or idle, so what decides is how many tokens they produce in an hour and how many of their hours are busy.

- **Only open-weight models, whose weights anyone can download and run, can be both owned and bought per token.** Even small ones catch up with the best models in time: for example, since 2024 those that fit a 48GB laptop [did so about 11 months later on average](https://epoch.ai/data-insights/laptop-open-models-eci-gap).
- **Compare with the API price of the model you'd run.** Small open-weight models are cheap to call, while large ones can [cost as much as a closed model](https://fireworks.ai/pricing). Providers differ too: for example, in December 2026 the price of an output token of gpt-oss-120b [varied 6-fold](https://openrouter.ai/openai/gpt-oss-120b).

The two tables below are examples of how to compare owning with an API: measure your own model on the GPUs you consider, and put in today's API prices for your own mix of input and output tokens. Both serve AI agents, which resend the whole conversation at each step, so requests are long and most of their input repeats the previous step's. APIs cache repeated input and charge less for it: both tables assume that the API caches 95% of the input, whatever share the server itself cached.

### One GPU

Qwen3.8-27B with fp8 weights on one RTX PRO 6000 Blackwell Workstation, serving 50 simulated coding agents, [measured in December 2026](https://www.tokenwatt.io/reports/ai301-rtxpro6000ws-qwen38-27b-kv-cache-cpu-disk-tiers-vllm033.html) with vLLM. A request averaged 48-57Ki input tokens and generated 300 output tokens. The rows differ in where the server keeps the [KV cache](../../inference/README.md#kv-caching) of earlier steps: in GPU memory only, or also in 128GiB of CPU memory, or on a local disk too.

The saving is what the API would charge a year for the measured requests a minute, nonstop, minus electricity for the card's measured 474-591W at an example 20¢/kWh. The rest of the computer and any air conditioning come on top: every 100W they draw takes about $175 a year off the saving. The example API prices per million tokens are $0.15 for uncached input, $0.0375 for cached input and $1.875 for output.

| KV cache kept in      | Input cached<br>by the server | Median wait for<br>the first token, s | Requests<br>a minute | Saving a year<br>at nonstop use |
| :-------------------- | ----------------------------: | ------------------------------------: | -------------------: | ------------------------------: |
| GPU memory            |                           31% |                                 41.26 |                  9.9 |                         $12,870 |
| GPU, CPU memory       |                           83% |                                  1.05 |                 16.8 |                         $25,860 |
| GPU, CPU memory, disk |                           95% |                                  0.80 |                 18.7 |                         $29,500 |

The payback is the purchase price divided by the saving: an example $15,000 that saves $12,870 a year pays back in 1.2 years.

- **Room for the KV cache is what pays:** with CPU memory and a disk to hold it, the card recomputes less of the input, so it serves more requests.
- **Work that can wait** can go to a batch API: where that halves the API price, the saving more than halves.

### Datacenter GPUs

DeepSeek V4.1 Flash with [fp4](../../training/dtype.md#fp4-formats) weights and speculative decoding, replaying recorded coding-agent sessions on one 8-GPU node, [measured in December 2026 by an open benchmark](https://inferencex.semianalysis.com/infx/agentx). A request averaged 130-159Ki input tokens and 1Ki output tokens. Each row is the most output per GPU with a median generation speed per request of at least 50 tokens/s, or at least 150 tokens/s. The H100 and the B200 have one row each: their best run, at the most requests tested, meets both speeds.

Generation speed is measured after the first token, while output tokens/s counts the whole run, reading the input included. The API charge covers both input and output, at example off-peak prices per million tokens: $0.15 for uncached input, $0.003 for cached input and $0.60 for output.

| GPU    | Setup                | Generation speed<br>per request, tokens/s | Output tokens/s<br>per GPU | API charge per<br>busy GPU-hour |
| :----- | :------------------- | ----------------------------------------: | -------------------------: | ------------------------------: |
| H100   | 28 requests, vLLM    |                                       209 |                        147 |                           $1.20 |
| MI355X | 1,280 requests, vLLM |                                        67 |                      5,000 |                          $35.67 |
| MI355X | 512 requests, ATOM*  |                                       197 |                      2,800 |                          $20.30 |
| B200   | 576 requests, vLLM   |                                       171 |                      2,927 |                          $21.51 |

\* ATOM is AMD's inference engine; this run kept part of the KV cache in CPU memory.

Owning costs more than the API when the GPU spends less of its time at the measured load than its owned cost per GPU-hour divided by the API charge per busy GPU-hour. If that share is above 100%, owning never pays.

### What else to weigh before paying per token

Cons of owning the GPUs:

- **Model quality:** the best models are usually closed and sold only per token, so paying per token typically gets you a better model than the open-weight ones you can run yourself, especially on one or two GPUs. If your work needs that quality, owning GPUs won't give it to you.

Pros of owning the GPUs:

- **Your GPUs get more useful over time:** open-weight models keep improving, so a newer one that fits your GPUs gives you better answers on the same hardware.
- **No spend or request limits:** providers can cap [how much you spend a month](https://developers.openai.com/api/docs/guides/rate-limits) or [how many requests run at once](https://deepinfra.com/pricing). If you pay per token, check that the limits fit your peak load.
- **Privacy and no tracking:** your prompts and the answers stay with you, and no provider can track what you ask or when. With a provider, check whether it [keeps them](https://developers.openai.com/api/docs/guides/your-data), for how long, whether you can turn that off, and whether keeping the data in one region costs extra.
- **It can work through a power outage:** for personal use, a battery or solar power lets you keep using AI during an extensive outage, when the internet is down or you're off-grid.

When you compare the prices:

- **Reasoning tokens,** which a model generates while working out an answer, can be billed as output [even when no visible answer comes back](https://developers.openai.com/api/docs/guides/reasoning).
- **Tokens differ between models:** the same text can become more tokens in one model than in another, for example [about 30% more](https://docs.claude.com/en/docs/about-claude/pricing) in newer Claude models than in older ones. Compare the cost of the same text, not the price per token.

Owning for inference costs less than an API only when your requests keep the GPUs busy above the break-even share, at the speed each request needs. Otherwise the API is cheaper, and the reasons left to own are privacy, no limits and working through power outages.

## Training: your loop, a provider's GPUs

With a training API, your script runs on a laptop or a CPU-only VM and prepares the batches, and can also compute the loss. It calls the provider's API to run the forward and backward passes, update the weights and generate text, all on the provider's GPUs, which hold the weights and the optimizer state. In reinforcement learning (RL), the rewards can be computed either by your script or on the provider's side. You have no cluster to set up or manage.

These services differ in what you can train and how they bill. Some services allow you to only train LoRA adapters, others full weights or both - the billing is per token or by GPU time.

- **An API billed per token, or a rented GPU:** compare what the same LoRA run costs each way. For example, if the API charges $0.75 per million training tokens, $8 pays for about 10.7 million tokens. If a GPU rents for $8 per hour, renting it is cheaper than the API only when it trains more than those 10.7 million tokens per hour, about 3,000 tokens/s, averaged over all the hours you pay for. Time a short run to see what yours does.
- **RL can leave GPUs waiting** for rewards and tool calls. Paying per token, you don't pay for the wait. If generation is billed on top of training, add the cost of its prompts and its generated tokens, each at their own rate.
- **Stop time-billed GPUs when training ends:** some providers keep billing after your script exits, until you release the GPUs or an idle timeout does.
- **If you don't need your own loop,** some providers train on a dataset you upload and [bill per token](https://docs.together.ai/docs/fine-tuning-pricing), for LoRA or all the weights.

Paying per token suits LoRA runs that are short or wait a lot. If your GPUs would stay busy, compare GPU-time services with renting.
