#!/usr/bin/env python3
"""
A training step with the AdamW update split over the two dies (locality domains) of a B200/B300, against the default
update on the whole GPU.

The step: a Llama-3.1-8B-shaped model without its output layer, random weights and tokens, the mean square of the last
hidden state as the loss, FSDP2 (ZeRO-3 mode), bf16 compute and gradient reduction, full activation checkpointing, one
sequence of --seq tokens per GPU, foreach AdamW.

--opt stock: one AdamW over all parameters, on the whole GPU.
--opt split: the parameters in two halves of about equal size, one AdamW per die. Each keeps its optimizer state in its
             die's memory and updates its half on that die's SMs. Parameters and gradients stay where FSDP2 put them.

Needs PyTorch 2.16+, cuda-bindings 13.4+, a 13.4+ user-mode driver (or cuda-compat), nvidia-ml-py and transformers.
Nothing is downloaded. Leave CUDA_VISIBLE_DEVICES unset: the energy counters are read by the GPU's index on the node.

  torchrun --nproc_per_node=8 locality-train-bench.py --opt stock --json stock.json
  torchrun --nproc_per_node=8 locality-train-bench.py --opt split --json split.json

Each takes about 6 minutes: --warmup steps, --min-seconds of measured steps, then the update alone, back to back for
--opt-seconds. It prints, and saves with every step's times in the --json file:

  step_ms_median            training step, the slowest GPU of each step
  opt_ms_median             optimizer update within the step, the slowest GPU of each step
  energy_j_per_step         energy consumption of all GPUs per step
  opt_only_power_w_per_gpu  update alone: power per GPU
  opt_only_j_per_update     update alone: energy consumption of all GPUs per update
"""
import argparse, json, os, statistics, sys, time
import pynvml
import torch, torch.distributed as dist
from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy
from transformers import LlamaConfig, LlamaModel
from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding

p = argparse.ArgumentParser()
p.add_argument("--opt", choices=["stock", "split"], required=True)
p.add_argument("--seq", type=int, default=32768)
p.add_argument("--layers", type=int, default=32)
p.add_argument("--warmup", type=int, default=10)
p.add_argument("--min-seconds", type=float, default=300)
p.add_argument("--opt-seconds", type=float, default=10)
p.add_argument("--json", required=True)
args = p.parse_args()

local = int(os.environ["LOCAL_RANK"])
torch.cuda.set_device(local)
dev = torch.device("cuda", local)
dist.init_process_group("nccl", device_id=dev)
rank, world = dist.get_rank(), dist.get_world_size()
pynvml.nvmlInit()
nvh = pynvml.nvmlDeviceGetHandleByIndex(local)
energy_j = lambda: pynvml.nvmlDeviceGetTotalEnergyConsumption(nvh) / 1e3

config = LlamaConfig(hidden_size=4096, intermediate_size=14336, num_attention_heads=32, num_key_value_heads=8,
                     num_hidden_layers=args.layers, vocab_size=128256, max_position_embeddings=131072,
                     rope_theta=500000.0, attn_implementation="sdpa")
with torch.device("meta"):
    model = LlamaModel(config)
mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.bfloat16)
for layer in model.layers:
    fully_shard(layer, mp_policy=mp)
fully_shard(model, mp_policy=mp)
model.to_empty(device=dev)
torch.manual_seed(0)
with torch.no_grad():
    for n, prm in model.named_parameters():
        if "norm" in n:
            prm.fill_(1.0)
        else:
            prm.normal_(0, 0.02)
with dev:
    model.rotary_emb = LlamaRotaryEmbedding(config)
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
model.train()
ids = torch.randint(0, config.vocab_size, (1, args.seq), device=dev, generator=torch.Generator(dev).manual_seed(1))

params = list(model.parameters())
info = {}
if args.opt == "stock":
    opt = torch.optim.AdamW(params, lr=1e-5, foreach=True)
    opts = [opt]
    def update():
        opt.step()
else:
    from torch.cuda.green_contexts import GreenContext, get_num_locality_domains
    nd = get_num_locality_domains(local)
    assert nd == 2, f"{nd} locality domains"
    ctxs = GreenContext.split(locality_domain_ids=(0, 1), device_id=local)
    streams = [c.Stream() for c in ctxs]
    pools = [torch.cuda.MemPool(allocator=torch.cuda.LocalizedAllocator(d, device=dev).allocator()) for d in range(2)]
    halves, size = [[], []], [0, 0]
    for prm in sorted(params, key=lambda t: -t.to_local().numel()):
        d = 0 if size[0] <= size[1] else 1
        halves[d].append(prm)
        size[d] += prm.to_local().numel()
    opts = [torch.optim.AdamW(h, lr=1e-5, foreach=True) for h in halves]
    info = dict(sm_counts=[c.sm_count for c in ctxs], domains=[c.locality_domain_id for c in ctxs], half_numel=size)
    def one(o, pool):
        with torch.cuda.use_mem_pool(pool, device=dev):
            o.step()
    def update():
        torch.cuda.execute_on_streams(streams, one, opts, pools)

def step():
    out = model(input_ids=ids).last_hidden_state
    loss = out.float().pow(2).mean()
    loss.backward()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    update()
    e1.record()
    for o in opts:
        o.zero_grad(set_to_none=True)
    return loss.item(), e0, e1

losses, steps = [], []
for i in range(args.warmup):
    losses.append(step()[0])
dist.barrier(); torch.cuda.synchronize()
t_start, en_start = time.perf_counter(), energy_j()
while True:
    t0 = time.perf_counter()
    loss, e0, e1 = step()
    t1 = time.perf_counter()
    steps.append(dict(ms=(t1 - t0) * 1e3, opt_ms=e0.elapsed_time(e1)))
    losses.append(loss)
    done = torch.tensor([t1 - t_start >= args.min_seconds], device=dev)
    dist.all_reduce(done, op=dist.ReduceOp.MIN)
    if done.item():
        break
torch.cuda.synchronize()
train_s, train_j = time.perf_counter() - t_start, energy_j() - en_start

# phase 2: the update alone; the gradients are refilled once so it has work to do
out = model(input_ids=ids).last_hidden_state
out.float().pow(2).mean().backward()
grads = [prm.grad for prm in params]
def update_only():
    for prm, g in zip(params, grads):
        prm.grad = g
    update()
t_end = time.perf_counter() + 2
while time.perf_counter() < t_end:
    update_only()
torch.cuda.synchronize(); dist.barrier()
n, t0, ej0 = 0, time.perf_counter(), energy_j()
while time.perf_counter() - t0 < args.opt_seconds:
    update_only(); n += 1
    if n % 20 == 0:
        torch.cuda.synchronize()
torch.cuda.synchronize()
opt_s, opt_j = time.perf_counter() - t0, energy_j() - ej0

mine = dict(rank=rank, steps=steps, losses=losses, train_s=train_s, train_j=train_j, opt_n=n, opt_s=opt_s,
            opt_j=opt_j, max_mem_gib=torch.cuda.max_memory_allocated() / 2**30, info=info)
allr = [None] * world
dist.all_gather_object(allr, mine)
if rank == 0:
    nsteps = len(steps)
    step_ms = [max(r["steps"][s]["ms"] for r in allr) for s in range(nsteps)]
    opt_ms = [max(r["steps"][s]["opt_ms"] for r in allr) for s in range(nsteps)]
    summary = dict(
        opt=args.opt, world=world, seq=args.seq, layers=args.layers, torch=torch.__version__, python=sys.version.split()[0],
        info=info, measured_steps=nsteps, measured_s=max(r["train_s"] for r in allr),
        step_ms_median=statistics.median(step_ms), step_ms_mean=statistics.fmean(step_ms),
        opt_ms_median=statistics.median(opt_ms), opt_ms_mean=statistics.fmean(opt_ms),
        energy_j_per_step=sum(r["train_j"] for r in allr) / nsteps,
        avg_power_w_per_gpu_train=sum(r["train_j"] / r["train_s"] for r in allr) / world,
        opt_only_updates_per_s=min(r["opt_n"] / r["opt_s"] for r in allr),
        opt_only_j_per_update=sum(r["opt_j"] / r["opt_n"] for r in allr),
        opt_only_power_w_per_gpu=sum(r["opt_j"] / r["opt_s"] for r in allr) / world,
        losses_first=allr[0]["losses"][:5], max_mem_gib=max(r["max_mem_gib"] for r in allr))
    print(json.dumps(summary, indent=1))
    with open(args.json, "w") as f:
        json.dump(dict(summary=summary, ranks=allr), f)
dist.destroy_process_group()
