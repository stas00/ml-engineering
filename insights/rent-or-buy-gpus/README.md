# Renting GPUs, Buying Them, or Paying per Token

Training or serving a model takes GPUs, and there are four ways to get them: rent them in the cloud, buy them, [lease](#when-buying-pays) them and run them yourself, or pay a provider per token and let it run the GPUs. Which one is cheapest depends mostly on how busy you'd keep the GPUs and for how long you'd need them. Owning pays off when you can keep them busy for years, while renting on demand or paying per token suits work that comes and goes.

This chapter covers what each choice really costs, including what the price quote leaves out, and how to calculate the break-even point for your own workload.

The two common, but quite distinct, use cases are:

1. [Small scale](#small-scale-1-2-gpus): one or two GPUs for development, fine-tuning or inference, in a workstation or a box on a desk.
2. [Large scale](#large-scale-8-gpu-servers-and-up): 8-GPU and larger high-end GPU servers and clusters in a datacenter.

You can also do without GPUs of your own:

- **Inference:** [pay a provider per token](#inference-owning-gpus-or-paying-per-token).
- **Training:** [drive a provider's GPUs from your own training loop](#training-your-loop-a-providers-gpus), paying per token or for GPU time.

## How long it takes for GPUs to pay for themselves

Cloud Service Providers (CSPs) buy GPUs in large numbers, have many customers and a full-time staff that runs everything. Even so, it takes them years to get their money back:

- **Amazon:** its CEO said in July 2026 that servers and network equipment [take a little less than 3 years to break even](https://stockanalysis.com/stocks/amzn/transcripts/657334-q2-2026/) on average, and stay useful for at least 5-6 years. So it's the 2-3 years after the break-even that make the profit.
- **Google:** the CEO of Google Cloud said in September 2026 that its AI servers [pay for themselves in less than 2 years](https://abc.xyz/investor/events/event-details/2026/Thomas-Kurian-CEO-of-Google-Cloud-at-the-Goldman-Sachs-Communacopia--Technology-Conference-on-Sep-8-2026-2026-GCjPPdDfmS/) on average, and that its own TPUs take half as long as its GPUs. Google creates the TPUs itself, so it doesn't have to buy them from another company.
- **SemiAnalysis,** a research firm, estimated in September 2025 that an NVIDIA B200 rented out on a 3-year contract at about $3 per GPU-hour [pays for itself around the end of the third year](https://www.linkedin.com/posts/semianalysis_there-is-a-great-way-to-run-a-neocloud-business-activity-7368827275196190720-7ud_), which leaves the fourth and fifth years to earn more.

A small operation usually needs longer than that:

- **It pays more** for [the servers, the network and the storage](#sxm-and-oam-gpus-require-an-expensive-server).
- **It's likely to use its staff less efficiently when it's too small.** If you have just a few dozen GPUs, it'd be very inefficient to [hire a full-time engineer](#when-buying-pays) to handle such a small cluster.
- **It has fewer GPUs to share the fixed costs.** For example, one spare server adds 12.5% to the price of 8 servers, but only 1.6% to the price of 64.
- **It pays for its own idle hours.** A CSP's customers on term contracts [pay for every hour](#what-renting-costs), whether they use the GPUs or not. When you own the GPUs, an idle hour brings you nothing.

So consider buying only if you'll need the GPUs for years and can keep them busy. Otherwise rent them or pay per token, and skip the parts of this chapter about buying. If your data can't leave your building, you can still lease servers and run them there.

## Small scale: 1-2 GPUs

One or two GPUs don't need a datacenter: a PCIe GPU with its own fans goes into an ordinary workstation, with no server to buy, no rack and no special cooling. Whether the GPU cools itself is what matters:

- **GPUs with their own fans** run in a tower: workstation GPUs, some inference accelerators and consumer GPUs. Consumer GPUs are the obvious choice for models that fit in their memory, but this book is about high-end GPUs, so consumer ones aren't covered here.
- **Passive GPUs** have only a heatsink and need a server chassis whose fans push air through them: e.g. A100 80GB PCIe, H100 NVL, L40S, RTX PRO 6000 Server Edition, MI350P.
  - **To run a passive GPU in a desktop,** you can replace its heatsink with a water block. [I did this with an A100 80GB PCIe](https://stasosphere.com/entrepreneur-being/262-getting-nvidia-a100-80gb-pcie-to-work-on-a-consumer-motherboard-with-custom-water-cooling/): PC fans couldn't keep it cool, but with water cooling it stayed at about 30°C under load. Buy a block made for that exact GPU: one for the A100 40GB doesn't fit the 80GB version. My motherboard also needed BIOS changes and a second GPU for the monitor.

A few examples of GPUs that can run in a desktop computer and aren't consumer ones:

- [NVIDIA RTX PRO 6000 Blackwell](https://www.nvidia.com/en-us/products/workstations/professional-desktop-gpus/rtx-pro-6000/): 96GB
- [NVIDIA RTX PRO 5000 Blackwell](https://www.nvidia.com/en-eu/products/workstations/professional-desktop-gpus/rtx-pro-5000/): 48GB or 72GB

Some desktop computers come with a GPU built in, for example AMD's [Ryzen AI Halo](https://www.amd.com/en/products/processors/desktops/ryzen/ryzen-ai-halo/ryzen-ai-max-plus-395.html) and NVIDIA's [Blackwell DGX Spark](https://www.nvidia.com/en-us/products/workstations/dgx-spark/) and [Blackwell DGX Station](https://www.nvidia.com/en-us/products/workstations/dgx-station/), but I'd question buying the DGX Station due to its insane price tag for a single gpu.

Before you buy:

- **Compare [memory bandwidth](../../compute/accelerator/README.md#accelerator-memory-size-and-speed), not only memory size.** The size decides which models fit, and the bandwidth limits how fast they run, in both training and inference. So check which type of memory you're paying for:
  - **HBM,** used in datacenter GPUs, is the fastest: for example, 7.1TBps in Blackwell DGX Station's GPU.
  - **GDDR,** used in workstation GPUs, is slower: for example, 1.8TBps in RTX PRO 6000.
  - **LPDDR5,** the ordinary memory that some desktop computers share between the CPU and the GPU, is much slower than HBM: for example, 0.27TBps in Blackwell DGX Spark. It can hold a large model, but runs it slowly.
  - **Some hardware mixes them and advertises the total.** For example, Blackwell DGX Station has 748GB, but only 252GB of it is HBM. The rest is LPDDR5X at 0.40TBps, 18x slower.
- **To develop code requiring 4+ GPUs on 1-2 GPUs,** split them, if they support it, with [MIG](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/supported-gpus.html) (Multi-Instance GPU) on NVIDIA or [partitioning](https://rocm.docs.amd.com/projects/amdsmi/en/develop/conceptual/partition.html) on AMD Instinct: each part acts as a separate, smaller GPU, so you can try various kinds of [model parallelism](../../training/model-parallelism/README.md) across them. See [Emulating multiple GPUs with a single GPU](../../training/emulate-multi-node.md#emulating-multiple-gpus-with-a-single-gpu).

### Running it at home or in an office

- **Power:** you pay for more than what the GPU draws:
  - **The rest of the computer:** the CPU, memory, drives and fans, plus what the power supply loses as heat. A plug-in power meter at the outlet shows the total.
  - **Air conditioning,** when the room needs it to remove that heat.
  - **What it adds up to:** each kW drawn around the clock costs about $1,750 a year at an example 20¢/kWh, assuming 24/7 full GPU utilization, which is almost never the case. For the real rate, check your electricity provider's prices, not your current bill: some providers charge more per kWh once you use more than a set amount.
- **The outlet:** a powerful computer may require a special high-amp outlet. To check, multiply the outlet's volts by its amps to get the watts it can give. In the US, a load that runs for 3 hours or more [may use only 80% of that](https://electricalflux.com/learn-components/how-many-watts-15-amp-20-amp-breaker):
  - **A regular US 15A outlet:** 120V x 15A = 1,800W, or 1,440W for long runs.
  - **A US 20A outlet:** 120V x 20A = 2,400W, or 1,920W for long runs.

    For example, NVIDIA requires a 20A circuit for a Blackwell DGX Station. Its power supply delivers up to 1,600W, and at about 89% efficiency takes 1,600W / 0.89 = 1,800W from the outlet. It also works from a regular 15A outlet:

    - **The 15A outlet itself doesn't slow it down:** its main GPU module and an optional second GPU share [a fixed 1,600W budget](https://docs.nvidia.com/dgx/dgx-station-development-guide/latest/dynamic-power-sloshing.html), whatever the outlet's amps.
    - **Many loads need less than that:** in a long GPU stress test the CPU and GPU [drew about 1,080W together, and the GPU didn't slow down](https://www.storagereview.com/review/msi-xpertstation-ws300-thermals-why-a-1300w-gb300-does-not-throttle-on-a-desk).
    - **The breaker can trip near full power:** with a second GPU, one owner [calculated peaks of up to 15.6A](https://al-engr.com/gb300-rtx6000-120v-power.html) for the computer alone. You'll likely have other things plugged into the same breaker, as it usually feeds several outlets, and they leave less for the computer: if they draw 400W, a 15A breaker has 1,440W - 400W = 1,040W left for long runs. A dedicated circuit avoids this.
    - **Low voltage can slow it down:** below 115V the power supply of some models, such as MSI's, [delivers only 1,300W](https://www.storagereview.com/review/msi-xpertstation-ws300-review-748gb-of-coherent-memory-and-20-petaflops-on-a-desk). A long cable or other devices on the same circuit can lower a 120V outlet that far.
  - **A regular outlet in most of the EU:** 230V x 16A = 3,680W, about twice the US 15A outlet, so it's enough for the DGX Station's 1,800W.
  - **Inside the computer,** the GPU also needs the right power cables: see [Supplying power to your own cards](../../compute/accelerator/README.md#supplying-power-to-your-own-cards).
- **Heat:** the computer heats the room like a space heater, as all the power it draws turns into heat. For example, a 4-accelerator workstation that draws [over 1,300W](https://www.theregister.com/on-prem/2025/11/27/blackhole-quietbox-tenstorrents-ai-workstation-reviewed/2113269) gives off nearly as much heat as a typical space heater, for as long as it's working. A small room will quickly get too hot to work in without ventilation or air conditioning. To size the air conditioner, count about 3,400 BTU/h for each 1,000W.
- **Noise:** it varies a lot between machines. For example, a Blackwell DGX Spark at full GPU load is a quiet 29dB at the user's seat, but a server with high-speed fans is too loud to work next to. A loud machine may require a dedicated noise-insulated room, which then needs its own cooling, as the insulation also keeps the heat in.
- **Used GPUs:** a used GPU may have problems. Ideally you'd stress test it before buying, but that's often not possible. It's also likely to have no warranty, so you couldn't RMA it, i.e. send it back to the manufacturer for a repair or a replacement. So prefer a seller who accepts returns, and test the GPU as soon as it arrives. Include a memory test, such as `memtest_vulkan`, as a GPU [can pass a graphics stress test and still have failing memory](https://wccftech.com/used-rtx-4090-furmark-trap-memtest-vulkan/).

Against renting, weigh the purchase and these running costs against the hours you'd pay for a rented GPU with as much memory and speed.

## Large scale: 8-GPU servers and up

At this scale you pay for much more than the GPUs:

- **A server** is the computer that the GPUs, usually 8, are installed in: the board they plug into, CPUs, memory, drives, network cards, power supplies and cooling. It can be bought with the GPUs or without them.
- **A rack** is the cabinet that servers are mounted in, together with network switches and power distribution. Some systems are sold as a whole rack, GPUs included.
- **A cluster** is many servers, in one or more racks, connected by a [fast network](../../network/README.md#inter-node-networking) and sharing storage.

### SXM and OAM GPUs require an expensive server

The fastest datacenter GPUs don't plug into a PCIe slot but come as modules: SXM from NVIDIA, and OAM, an open standard used by AMD and Intel, among others. They can't go into an ordinary computer motherboard. They plug into a board that holds 4 or 8 of them, and require a server built around that board. When you work out the price:

- **A cluster costs more than its servers.** For example, in August 2025 one of the largest cloud companies would pay [about a third more on top of each 8x H100 server](https://newsletter.semianalysis.com/p/h100-vs-gb200-nvl72-training-benchmarks), GPUs included, for the network, storage and other items: $1 for every $3 spent on servers. Smaller buyers paid more, both for the servers and for the rest.
- **A denser system can cost more per GPU.** In the same comparison, a GB200 NVL72, a rack of 72 GPUs sold as one system, cost 1.6-1.7x as much per GPU as the H100 server, with network and storage included in both.
- **The price of a new server can go up,** for example when [memory gets more expensive](https://newsletter.semianalysis.com/p/the-great-gpu-shortage-rental-capacity), so work from a current quote.

What a server needs:

- **Power:** it tends to grow with each generation. For example, a [DGX H100](https://docs.nvidia.com/dgx/dgxh100-user-guide/introduction-to-dgxh100.html) draws up to 10.2kW and a [DGX B300](https://docs.nvidia.com/dgx/dgxb300-user-guide/introduction-to-dgxb300.html) 15kW, both at 200-240V.
- **A rack that can take it:** check the rack's power, height and weight limits. In a 2026 survey of datacenters, [the most common rack density was 4-5kW](https://uptimeinstitute.com/uptime_assets/77a6191bef6c85cb4ac9bfb169ddc313cae517030b48709697b1f80bc10edc90-uptime-institute-global-data-center-survey-results-2026.pdf), less than either of these servers needs. For example, a DGX B300 weighs 168kg and takes 10U of rack height: a U (rack unit) is 4.45cm, and a typical rack has 42U.
- **Cooling:** some 8-GPU servers are air-cooled, others need liquid cooling. Air cooling [becomes impractical above about 50kW per rack](https://www.datacenterknowledge.com/ai-data-centers/ai-rack-density-s-real-limits-power-cooling-failure-risk), and denser systems are liquid-cooled, for example the [120kW](https://newsletter.semianalysis.com/p/datacenter-anatomy-part-2-cooling-systems) GB200 NVL72 from NVIDIA and the [245kW](https://www.hpe.com/us/en/collaterals/collateral.a50014674enw.html) Helios from AMD.

**Used servers and racks without GPUs** can cost much less than new ones, especially those made for older GPUs. You then buy the GPUs separately, and older ones are likely to cost less too, as owners often want to get rid of their older hardware to replace it with newer. Before you buy:

- **Check that the server takes the GPUs you plan to put in it.** For example, a server built for SXM GPUs can't take OAM ones, and one built for A100 SXM GPUs can't take H100 ones.
- **Check the power, rack and cooling** it needs, same as for a new one.
- **Ask about the warranty and returns:** as with [used GPUs](#running-it-at-home-or-in-an-office), there may be none. Stress test the server and the GPUs as soon as they arrive.
- **Compare the cost of the work, not only the price:** older GPUs need more hours for the same job. See [Getting stuck with an older generation](#getting-stuck-with-an-older-generation).
- **Compare current offers,** as prices don't only fall with age: for example, a used 8x A100 server with its GPUs, a 2020 design, [sold in September 2026](https://certifiedstrategic.com/insights/used-gpu-resale-prices-australia-2026) for less than half its price of two years earlier, but for a fifth more than one year earlier.

### What owning costs besides the hardware

Work out each of these for your own setup. The rates are examples, and the electricity, colocation and staff rows are for one 8x B300 server that draws up to 15kW:

| Cost                                                                                                 | What it depends on                                                                                                | Example                                                                                                                                                                                                                                                                                     |
| :--------------------------------------------------------------------------------------------------- | :---------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Network and storage                                                                                  | how many servers there are, how fast they're connected, how much data you keep                                    | about a third on top of the server's price in the [example above](#sxm-and-oam-gpus-require-an-expensive-server)                                                                                                                                                                            |
| Electricity                                                                                          | the [power drawn](../../compute/accelerator/README.md#power-consumption) and the local rate                       | ~131,000kWh/year at full draw: ~$13.1k at 10¢/kWh                                                                                                                                                                                                                                           |
| Cooling and power losses                                                                             | how efficient the datacenter is                                                                                   | about [+50% on the electricity at an average site](https://datacenter.uptimeinstitute.com/rs/711-RIA-145/images/UptimeInstitute.GlobalDataCenterSurvey.2026.pdf), [+10-15% at the largest cloud companies](https://newsletter.semianalysis.com/p/datacenter-anatomy-part-2-cooling-systems) |
| Colocation (rented datacenter space and power)                                                       | the power you reserve                                                                                             | ~$36k/year at $200 per kW per month                                                                                                                                                                                                                                                         |
| Software, if licensed                                                                                | the license terms                                                                                                 | NVIDIA AI Enterprise is licensed per GPU                                                                                                                                                                                                                                                    |
| [Spare servers](../../training/fault-tolerance/README.md#always-plan-to-have-more-nodes-than-needed) | how much downtime you can accept                                                                                  | 5-10% of the servers                                                                                                                                                                                                                                                                        |
| Staff                                                                                                | how many hours of work the servers need, for both the software (system administration) and the hardware (repairs) | ~$20k/year: 10 hours of administration a month at $150 per hour, and about 7 hours of repairs a year at $250 per hour                                                                                                                                                                       |

PUE (power usage effectiveness) is the datacenter's total power divided by the power its computing equipment draws: a PUE of 1.5 is the +50% in the cooling row.

And the costs that are easy to miss:

- **Reserved power is paid whether used or not:** colocation charges a fixed monthly commitment for it. Ask whether electricity and cooling are included or billed on top.
- **Months can pass before the first job,** or years when datacenter space is scarce: in mid-2026, for example, [most tenants signing for North American datacenter space contracted for 2028 delivery](https://www.jll.com/en-us/insights/market-dynamics/north-america-data-centers). The servers also have to be built, [burned in](../how-to-choose-cloud-provider.md#accelerators-need-to-be-burned-in), i.e. stress-tested to catch early failures, delivered and installed.
- **Hardware breaks, and you fix it.** Among new GPUs, [as many as 10% can fail early on](../../training/fault-tolerance/README.md#preferring-fixed-accelerator-allocations-to-dynamic-ones), and more fail later. The optical modules that connect the network's fiber cables are [expensive and fail often](https://newsletter.semianalysis.com/p/ai-neocloud-playbook-and-anatomy) too.
- **Hiring:** qualified datacenter staff are hard to find. Good [system administrators](../how-to-choose-cloud-provider.md#system-administration) who know ML workloads are hard to find too.
- **The resale price is unknown:** one estimate values a used GPU at [what it can still earn in rent](https://www.silicondata.com/blog/gpu-rents-outrun-forward-curve-h100-b200), which goes up and down. Check that buying still pays if you get nothing back.

### What renting costs

Rent is quoted per instance or per GPU-hour, on demand or for a term; divide an instance's rate by its GPUs to compare. A term contract commits you to paying for every hour of the term, or to a minimum spend, whether you use the GPUs or not. For current prices, google the GPU's name with "price per hour", e.g. "B300 price per hour".

- **Rents swing both ways,** so a long contract at a fixed rate can end up well above or below the market. For example, one H100 rent index [fell by more than half from late 2023 to October 2025](https://gpu-index.semianalysis.com/), and another [rose 57%](https://www.silicondata.com/blog/gpu-rents-outrun-forward-curve-h100-b200) in the year to late November 2026.
- **A long contract can leave you with an older GPU generation,** as you keep the same GPUs until it ends. Before you sign, negotiate [the move to newer GPUs](../how-to-choose-cloud-provider.md#next-generation-accelerator-migration), and expect to pay extra for it. With short rentals you can switch when each one ends.
- **List prices are where bargaining starts:** see [How to get the best price](../../compute/accelerator/README.md#how-to-get-the-best-price).
- **The rent isn't the whole cost:** [support](../how-to-choose-cloud-provider.md#must-have-paid-support-included) can be billed on top, for example as a percentage of the bill, and you pay for the hours lost to failures. In one model of a large training run, failures [added 6% to the cost at the best providers and 21% at weaker ones](https://newsletter.semianalysis.com/p/how-much-do-gpu-clusters-really-cost), assumed to fail more often and to take longer to recover. An owned cluster loses time to failures too.

### When buying pays

The owned cost per GPU-hour is the purchase plus the running costs over the years you keep the hardware, divided by the number of GPUs and the hours in those years. An example with round numbers for 8-GPU servers bought for $600,000 each, to be replaced with your own quotes:

| Per GPU-hour                                             | 1 server<br>(8 GPUs) | 64 servers<br>(512 GPUs) |
| :------------------------------------------------------- | -------------------: | -----------------------: |
| The price, spread over 5 years                           |                $1.71 |                    $1.71 |
| Network and storage, a third of the price                |                    - |                    $0.57 |
| Spare servers, 5% of the price                           |                $0.09 |                    $0.09 |
| Power at full draw (15kW per server), PUE 1.5, $0.10/kWh |                $0.28 |                    $0.28 |
| Colocation at $200 per kW per month                      |                $0.51 |                    $0.51 |
| System administration at $150 per hour                   |                $0.26 |                    $0.03 |
| Hardware repairs at $250 per hour                        |                $0.02 |                    $0.02 |
| **Total**                                                |            **$2.87** |                **$3.22** |

Rows are rounded; the total is their unrounded sum. The example pays for power separately; some colocation fees already include it.

- **Network and storage** are left out for one server: it has no other servers to connect to, and the example assumes its own drives are enough. That's why it breaks even sooner than the 64 servers below.
- **Spare servers** can't be bought in fractions, so for one server the 5% is a budget for spare parts instead.
- **System administration** is 10 hours a month for one server and 80 for 64, as identical servers are managed together.
- **Hardware repairs** are 6 hours each, about one a year for every 7 GPUs, and can be done by the datacenter's technicians.

At some point hiring a full-time engineer is likely to be more cost-effective than paying per hour. For example, at $150 per hour, a $200,000 a year engineer costs less once you need more than about 110 hours a month.

- **Against on-demand rent,** which stops when you release the GPUs, owning is cheaper once the GPUs are busy more than the owned cost divided by the rent: at an example $9 per GPU-hour, 32% of the time for one server and 36% for 64, over all 5 years.
- **Against a term contract,** which is paid when idle just like owned hardware: at an example $5 per GPU-hour on a 3-year contract, and if the GPUs are never idle, one server takes about 2.3 years to break even, and 64 servers 2.9 years. A 1-year contract costs more per hour, an example $7, but it doesn't tie you to the same GPUs for 3 years.
- **Breaking even isn't a saving yet.** Only the time after that is a saving, and only if you still need the GPUs then. The 64 servers break even just before the 3-year contract would end, so most of what they save depends on the rent after that.
  - **If the 64 servers are idle 20% of the time,** and the same work would fit on 20% fewer rented ones, it takes 3.8 years to break even, assuming the rent stays at $5 after the contract ends.
- **You can lease the servers instead of buying them.** A finance company pays for them, and you pay it monthly, usually for 2-5 years. They can run in your own building or in a datacenter, and power, space and staff are still your cost. Depending on the lease, at the end you own the servers, or you choose between giving them back and buying them for what they're worth then.
- **[comma.ai](https://blog.comma.ai/datacenter/)** estimates its own datacenter cost a fifth or less of what the same work would have cost in the cloud; it cools with outside air and is run by a couple of engineers and technicians.

Sustained use favours buying, but the actual break-even depends on the quote and how long you keep the hardware.

### Getting stuck with an older generation

The GPUs you buy stay the same for the years you own them, while faster ones keep coming out:

- **A new generation is faster at the data types you already use,** though training usually speeds up by less than the [peak TFLOPS](../../compute/accelerator/README.md#tflops-comparison-table) do. [When Is It Worth Upgrading GPUs?](../when-to-upgrade-gpus/README.md) shows how to measure it for your own workload.
- **It often adds a more efficient data type,** which older GPUs can't use. For example, NVIDIA's H100 added fp8, which the A100 before it lacks, and AMD's MI355X added fp4, which the MI325X before it lacks. That can speed training up again, if your model trains well in it and your software supports it. See [ML dtype progression](../../training/dtype.md#ml-dtype-progression).
- **Before you buy, compare the cost of a training run, not of a GPU-hour.** If the same run takes half as many GPU-hours on a newer GPU, renting that one is cheaper at anything below twice the owned cost: $6.44 per GPU-hour you use, against the $3.22 of the [example's](#when-buying-pays) 64 servers, even if the owned GPUs are never idle.
- **After you buy, the price is already spent.** Weigh the new rent against the running costs you'd stop paying and what the server would sell for.
- **Count the years you'll really keep the GPUs.** Replaced after 3 years instead of 5, the $3.22 of the example's 64 servers becomes $4.80, before resale.

## Inference: owning GPUs or paying per token

An inference provider runs the GPUs and charges per million tokens read and written. Most of what owned GPUs cost goes on whether they work or idle, so what decides is how many tokens they produce in an hour and how many of their hours are busy.

- **Only open-weight models, whose weights anyone can download and run, can be both owned and bought per token.** Even small ones catch up with the best models in time: for example, since 2024 those that fit a 48GB laptop [did so about 11 months later on average](https://epoch.ai/data-insights/laptop-open-models-eci-gap), though the gap has been growing.
- **Compare with the API price of the model you'd run.** Small open-weight models are cheap to call, while large ones can [cost as much as a closed model](https://deepinfra.com/pricing). Providers differ too: for example, in December 2026 the price of an output token of gpt-oss-120b [varied 6-fold](https://openrouter.ai/openai/gpt-oss-120b).

The two sections below are examples of how to compare owning with an API: measure your own model on the GPUs you consider, and put in today's API prices for your own mix of input and output tokens. Both serve AI agents, which resend the whole conversation at each step, so requests are long and most of their input repeats the previous step's. APIs cache repeated input and charge less for it: both examples assume that the API caches 95% of the input, whatever share the server itself cached.

### One GPU

Qwen3.8-27B with fp8 weights on one RTX PRO 6000 Blackwell Workstation, serving 50 simulated coding agents, [measured in December 2026](https://www.tokenwatt.io/reports/ai301-rtxpro6000ws-qwen38-27b-kv-cache-cpu-disk-tiers-vllm033.html) with vLLM, which kept the [KV cache](../../inference/README.md#kv-caching) in GPU memory, in 128GiB of CPU memory and on a local disk. It served 18.7 requests a minute. A request averaged 57Ki input tokens and generated 300 output tokens.

Here is how long the computer takes to pay for itself at this load. The example prices are $30,000 for the whole computer, including the GPU, 20¢/kWh for electricity, and these API prices per million tokens: $0.04 for uncached input, $0.018 for cached input and $1.35 for output.

- **API charge per request:** with 95% of the input cached, a million input tokens cost 5% x $0.04 + 95% x $0.018 = $0.0191. So 57Ki input tokens cost $0.001115, and 300 output tokens cost $0.000405, which makes $0.001520.
- **API charge a year:** 18.7 requests a minute, 24 hours a day, are 9.83 million requests a year, which cost $14,940.
- **Electricity a year:** the GPU's measured 474W and an example 350W for the rest of the computer use 7,218kWh, which costs $1,440. If you need air conditioning, every 100W it draws adds about $175.
- **Saving a year:** $14,940 - $1,440 = $13,500.
- **Break-even time:** $30,000 / $13,500 = 2.2 years.

Few computers are that busy. If this one works 12 hours a day and is turned off the rest of the time, the break-even time is 4.4 years. If it works 40 hours a week, it's 9.3 years.

Work that can wait can go to a batch API. If that halves the API price, the break-even time becomes 5 years even at 24 hours a day.

### Datacenter GPUs

DeepSeek V4.1 Flash with [fp4](../../training/dtype.md#fp4-formats) weights and speculative decoding, replaying recorded coding-agent sessions on one 8-GPU node, [measured in December 2026 by an open benchmark](https://inferencex.semianalysis.com/infx/agentx). A request averaged 130-159Ki input tokens and 1Ki output tokens. Each row is the most output per GPU with a median generation speed per request of at least 50 tokens/s, or at least 150 tokens/s. The H100 and the B200 have one row each: their best run, with the most agents tested, meets both speeds.

Generation speed is measured after the first token, while output tokens/s counts the whole run, reading the input included. The API charge covers both input and output, at example prices per million tokens: $0.035 for uncached input, $0.001 for cached input and $0.22 for output.

| GPU    | Setup                | Generation speed<br>per request, tokens/s | Output tokens/s<br>per GPU | API charge per<br>busy GPU-hour |
| :----- | :------------------- | ----------------------------------------: | -------------------------: | ------------------------------: |
| H100   | 28 agents, vLLM      |                                       209 |                        147 |                           $0.35 |
| MI355X | 1,280 agents, vLLM   |                                        67 |                      5,000 |                          $10.45 |
| MI355X | 512 agents, ATOM*    |                                       197 |                      2,800 |                           $5.94 |
| B200   | 576 agents, vLLM     |                                       171 |                      2,927 |                           $6.28 |

\* ATOM is AMD's inference engine; this run kept part of the KV cache in CPU memory.

The break-even share is how much of the time a GPU has to be busy at the measured load for owning it to cost the same as the API over the 5 years. Here is the math for the first MI355X row, with an example owned cost of $2.87 per GPU-hour, the one-server total from [When buying pays](#when-buying-pays):

- **Input:** the GPU reads 2,403 million tokens an hour. With 95% of them cached, a million costs 5% x $0.035 + 95% x $0.001 = $0.0027, so the API would charge $6.49.
- **Output:** 5,000 tokens/s is 18 million tokens an hour, which cost $3.96 at $0.22 per million.
- **API charge per busy GPU-hour:** $6.49 + $3.96 = $10.45.
- **Break-even share:** $2.87 / $10.45 = 27%. If the GPU is busy less than 27% of the time, the API costs less. To break even in 3 years instead of 5, it has to be busy 39% of the time.

The measured load is 1,280 coding agents working at the same time, so being busy 27% of the time takes a lot of users. If the share is above 100%, owning costs more than the API even when the GPU is never idle. This is the case for the H100 row: the API would charge $0.35 for a busy hour's work, against the same owned cost of $2.87.

### What else to weigh before paying per token

Cons of owning the GPUs:

- **Model quality:** the best models are usually closed, so you can't download their weights and run them yourself. Paying per token typically gets you a better model than the open-weight ones you can run, especially on one or two GPUs. If your work needs that quality, owning GPUs won't give it to you.

Pros of owning the GPUs:

- **Your GPUs get more useful over time:** open-weight models keep improving, so a newer one that fits your GPUs gives you better answers on the same hardware.
- **No spend or request limits:** providers can cap [how much you spend a month](https://developers.openai.com/api/docs/guides/rate-limits) or [how many requests run at once](https://deepinfra.com/pricing). If you pay per token, check that the limits fit your peak load.
- **Privacy and no tracking:** your prompts and the answers stay with you, and no provider can track what you ask or when. With a provider, check whether it [keeps them](https://developers.openai.com/api/docs/guides/your-data), for how long, whether you can turn that off, and whether keeping the data in one region costs extra.
- **It can work through a power outage:** for personal use, a battery or solar power lets you keep using AI during an extensive outage, when the internet is down or you're off-grid.

When you compare the prices:

- **Reasoning tokens,** which a model generates while working out an answer, can be billed as output [even when no visible answer comes back](https://developers.openai.com/api/docs/guides/reasoning).
- **Tokens differ between models:** the same text can become more tokens in one model than in another, for example [about 30% more](https://docs.claude.com/en/docs/about-claude/pricing) in newer Claude models than in older ones. Compare the cost of the same text, not the price per token.

Owning for inference costs less than an API only when your requests keep the GPUs busy above the break-even share, at the speed each request needs. Otherwise the API is cheaper, and the reasons left to run your own GPUs, bought or leased, are privacy, no limits and working through power outages.

## Training: your loop, a provider's GPUs

With a training API, your script runs on a laptop or a CPU-only VM and prepares the batches, and can also compute the loss. It calls the provider's API to run the forward and backward passes, update the weights and generate text, all on the provider's GPUs, which hold the weights and the optimizer state. In reinforcement learning (RL), the rewards can be computed either by your script or on the provider's side. You have no cluster to set up or manage.

These services differ in what you can train and how they bill. Some services allow you to only train LoRA adapters, others full weights or both - the billing is per token or by GPU time.

- **An API billed per token, or a rented GPU:** compare what the same LoRA run costs each way. For example, if the API charges $0.75 per million training tokens, $8 pays for about 10.7 million tokens. If a GPU rents for $8 per hour, renting it is cheaper than the API only when it trains more than those 10.7 million tokens per hour, about 3,000 tokens/s, averaged over all the hours you pay for. Time a short run to see what yours does.
- **RL can leave GPUs waiting** for rewards and tool calls. Paying per token, you don't pay for the wait. If generation is billed on top of training, add the cost of its prompts and its generated tokens, each at their own rate.
- **Stop time-billed GPUs when training ends:** some providers keep billing after your script exits, until you release the GPUs or an idle timeout does.
- **If you don't need your own loop,** some providers train on a dataset you upload and [bill per token](https://docs.together.ai/docs/fine-tuning-pricing), for LoRA or all the weights.

Paying per token suits LoRA runs that are short or wait a lot. If your GPUs would stay busy, compare GPU-time services with renting.

## Does a DGX Station pay for itself?

This compares buying a Blackwell DGX Station with paying per token for the same model, the December 2026 release of DeepSeek V4.1 Flash. Its 510GB of weights don't fit in the Station's 252GB of HBM, so the rest is read from the CPU's memory.

- **Online requests:** 84Ki input tokens, 95% of them cached, and 1Ki output tokens, about [a typical request for this model on OpenRouter](https://www.benchleader.com/models/deepseek-v4-1-flash-1214).
- **Batch requests,** which can wait: 200 input and 16Ki output tokens, as when generating reasoning data to train another model.
- **The Station:** around $100K, plus up to $3,060 a year for electricity: [1,800W](#running-it-at-home-or-in-an-office), the most it draws, around the clock at 19.4¢/kWh, the average price in US cities, without cooling the room.
- **The API:** the cheapest provider for each kind of request, among [those on OpenRouter that state fp8](https://openrouter.ai/api/v1/models/deepseek/deepseek-v4.1-flash-1214/endpoints). The Station runs the original weights, a mix of fp8 and [mxfp4](../../training/dtype.md#fp4-formats), which vLLM labelled fp8 in this model's earlier releases. The [datacenter example](#datacenter-gpus) has other prices, as its provider states fp4. Per million tokens:
  - **Online:** $0.0549 for uncached input, $0.001098 for cached input and $0.2196 for output.
  - **Batch:** $0.15 for uncached input and $0.12 for output.
- **The Station's speed:** estimated from [one owner's measurements](https://github.com/sybil-solutions/deepseek-v4.1-flash-gb300) with a heavily patched vLLM, which I haven't verified:
  - **One online request** generates 294 tokens/s for code, but only 172.6 for prose. The table's speeds are slightly lower, as they include reading the uncached input, at the 76,490 tokens/s of the owner's test with one long prompt.
  - **24 and 196 online requests** are assumed to generate at the owner's 843 and 1,785 output tokens/s, slowed down by reading the uncached input at the owner's 48,474 tokens/s. The owner replayed requests whose input was already cached, and in the 196-request test it was about half as long as the 84Ki used here, so the real speed may be lower.
  - **Batch requests** are assumed to generate as fast as in a test that timed only the generation, with speculative decoding, 512 output tokens per request and the whole [KV cache](../../inference/README.md#kv-caching) in HBM. With 16Ki outputs the KV cache is larger, so the real speed may be lower.

The table shows how many years of nonstop use it takes for the saved API charges to cover the Station and its electricity. The API price either stays the same, or falls gradually by one of two rates [measured from January 2025 to July 2026](https://arxiv.org/abs/2608.29843): 7% a year for the same model, or 40% a year for the same capability, through newer models. The second rate is uncertain: the paper's range for it goes from a fall of 65% a year to a rise of 10%, and its main estimate shows no fall at all from January to July 2026. "Never" means that the saved charges never add up to the cost of the Station and its electricity. Output tokens/s per request is the total divided by the number of requests.

| Requests at once | Output tokens/s<br>per request | Output<br>tokens/s | API charge a year,<br>starting price | Years to pay off,<br>same price | Years to pay off,<br>-7% a year | Years to pay off,<br>-40% a year |
| :--------------- | -----------------------------: | -----------------: | -----------------------------------: | ------------------------------: | ------------------------------: | -------------------------------: |
| 1 online, code   |                          289.3 |                289 |                               $4,900 |                            54.1 |                           never |                            never |
| 1 online, prose  |                          171.0 |                171 |                               $2,900 |                           never |                           never |                            never |
| 24 online        |                           32.7 |                786 |                              $13,300 |                             9.7 |                           never |                            never |
| 196 online       |                            7.9 |              1,546 |                              $26,200 |                             4.3 |                             5.4 |                            never |
| 196 batch        |                           43.7 |              8,569 |                              $32,900 |                             3.3 |                             3.9 |                            never |

Here is the math for the 196 online requests at the same price:

- **API charge per request:** a million input tokens cost 5% x $0.0549 + 95% x $0.001098 = $0.003788. So 84Ki input tokens cost $0.000326, and 1Ki output tokens cost $0.000225, which makes $0.000551.
- **API charge a year:** 1,546 output tokens/s make 47.6 million requests of 1Ki output tokens a year, which cost $26,200.
- **Break-even time:** $100,000 / ($26,200 - $3,060) = 4.3 years.

What can change these results, with the API price staying the same:

- **Idle time:** busy half the time, the Station takes at least twice as long to pay off. The 196 batch requests pay it off in 4 years if they keep it busy about 85% of the time.
- **A KV cache that doesn't fit in HBM:** with part of it in the CPU's memory, the batch speed was 6,804 tokens/s, which makes the break-even time 4.3 years.
- **The software:** with stock vLLM, the same owner's 196 online requests generated 5 times slower, and uncached input was read 4 times slower. At those speeds the API would charge about $5,400 a year for them, so the Station would take over 40 years to pay off.
- **The provider:** at DeepSeek's own [off-peak price](https://api-docs.deepseek.com/quick_start/pricing), an online request costs 2.7 times as much and a batch request 4.9 times as much. If all requests were charged at it, the Station would pay off in 1.5 years with 196 online requests and in 0.6 years with 196 batch ones.

Against the cheapest API that states fp8, 196 online requests running nonstop pay for the Station in about 4.3 years if the API price stays the same, and in 5.4 years if it falls 7% a year. The first is within the 5 years used in [When buying pays](#when-buying-pays), but only if the Station generates at least 1,360 output tokens/s with requests this long. With 24 online requests or fewer, it takes almost 10 years or more, or never pays off. Batch requests that keep it busy nonstop at the table's speed pay for it in 3.3 years if the API price stays the same, and in 3.9 years if it falls 7% a year. If it falls 15% a year or more, they need over 5 years or never do. If your use doesn't pay for the Station, buy it only for [the other benefits of owning](#what-else-to-weigh-before-paying-per-token).

## Conclusion

Pros of buying GPUs:

- **It can cost less than renting,** if you keep the GPUs busy for years. In the [examples above](#when-buying-pays), GPUs that are never idle pay for themselves in 2.3-2.9 years, compared with renting them on a 3-year contract. Most of the saving comes after the contract would end, and depends on what renting costs by then.
- **It can cost less than paying per token,** if you have enough requests to keep the GPUs busy. The [one-GPU example](#one-gpu) pays for itself in 2.2 years when it serves 50 agents around the clock.
- **Your prompts and data stay with you,** and there are no spend or request limits.
- **The same GPUs get more useful over time,** as open-weight models keep improving.

Cons of buying GPUs:

- **Idle GPUs take longer to pay for themselves.** If the computer in the one-GPU example works only 40 hours a week and is turned off the rest of the time, it takes 9.3 years instead of 2.2.
- **You pay for much more than the GPUs.** In the 512-GPU example, network, storage, power, datacenter space, spares and staff nearly double what you pay for the GPUs and the servers they come in.
- **You run them yourself:** it can take months before the first job runs, hardware breaks and you have to fix it, and good staff are hard to find.
- **You keep the same GPUs for years,** while faster ones keep coming out, and you don't know what yours will sell for.
- **You can't run the best models on them,** as those are usually closed.
