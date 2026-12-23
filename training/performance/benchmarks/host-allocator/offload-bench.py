#!/usr/bin/env python
"""
A GPU training step whose optimizer runs on the CPU, to see whether the host allocator (LD_PRELOAD) changes it:
DeepSpeed ZeRO-2 with offload_optimizer=cpu (DeepSpeedCPUAdam), Llama-3.1-8B's shape with random weights, bf16,
activation checkpointing, 1 sequence of --seqlen tokens per GPU, random token ids (no data loader).

Launch with torchrun on 8 GPUs, with OMP_NUM_THREADS set to the physical cores per rank. Rank 0 prints the step time
(median over the steps after the warmup) and every rank's CPU time, page faults and peak RSS, summed or maxed.
"""
import argparse, json, os, resource, statistics, time
import torch, torch.distributed as dist
import deepspeed
from transformers import LlamaConfig, LlamaForCausalLM

p = argparse.ArgumentParser()
p.add_argument("--seqlen", type=int, default=32768)
p.add_argument("--steps", type=int, default=20)
p.add_argument("--warmup", type=int, default=10)
p.add_argument("--json", default=None)
p.add_argument("--local_rank", type=int, default=0)
args = p.parse_args()

def mapped_allocators():
    with open("/proc/self/maps") as f:
        libs = {l.split()[-1] for l in f if "malloc" in l or "jemalloc" in l}
    return sorted(os.path.basename(l) for l in libs) or ["glibc (none preloaded)"]

deepspeed.init_distributed()
rank, world = dist.get_rank(), dist.get_world_size()
dev = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
torch.cuda.set_device(dev)
torch.manual_seed(0)
cfg = LlamaConfig(hidden_size=4096, intermediate_size=14336, num_hidden_layers=32, num_attention_heads=32,
                  num_key_value_heads=8, vocab_size=128256, max_position_embeddings=131072, rope_theta=500000.0,
                  torch_dtype=torch.bfloat16, attn_implementation="sdpa", use_cache=False)
with torch.device(dev):
    model = LlamaForCausalLM(cfg).to(torch.bfloat16)
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
model.train()
ds_config = {
    "train_micro_batch_size_per_gpu": 1,
    "gradient_accumulation_steps": 1,
    "bf16": {"enabled": True},
    "optimizer": {"type": "AdamW", "params": {"lr": 1e-5}},
    "zero_optimization": {"stage": 2, "offload_optimizer": {"device": "cpu", "pin_memory": True},
                          "overlap_comm": True, "contiguous_gradients": True},
    "steps_per_print": 1000000,
}
engine, *_ = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=ds_config)
if rank == 0:
    print(f"allocator: {', '.join(mapped_allocators())}; MALLOC_CONF={os.environ.get('MALLOC_CONF', '')}; "
          f"OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS')}")
    print(f"torch {torch.__version__}, deepspeed {deepspeed.__version__}, {world} ranks, seqlen {args.seqlen}")

times, r0 = [], None
for s in range(args.steps):
    if s == args.warmup:
        r0 = resource.getrusage(resource.RUSAGE_SELF)
    ids = torch.randint(0, cfg.vocab_size, (1, args.seqlen), device=dev)
    torch.cuda.synchronize(); dist.barrier()
    t0 = time.perf_counter()
    loss = engine(input_ids=ids, labels=ids).loss
    engine.backward(loss)
    engine.step()
    torch.cuda.synchronize()
    times.append(time.perf_counter() - t0)
    if rank == 0:
        print(f"step {s}: {times[-1] * 1000:.0f} ms", flush=True)
r1 = resource.getrusage(resource.RUSAGE_SELF)
mine = torch.tensor([statistics.median(times[args.warmup:]), r1.ru_utime - r0.ru_utime, r1.ru_stime - r0.ru_stime,
                     float(r1.ru_minflt - r0.ru_minflt), r1.ru_maxrss / 1024], dtype=torch.float64, device=dev)
allv = [torch.zeros_like(mine) for _ in range(world)]
dist.all_gather(allv, mine)
if rank == 0:
    allv = torch.stack(allv).cpu()
    n = args.steps - args.warmup
    res = dict(allocator=mapped_allocators(), malloc_conf=os.environ.get("MALLOC_CONF", ""),
               step_ms_median_max_rank=1000 * allv[:, 0].max().item(),
               user_s_per_step=allv[:, 1].sum().item() / n, sys_s_per_step=allv[:, 2].sum().item() / n,
               minflt_per_step=allv[:, 3].sum().item() / n, peak_rss_mib_max_rank=allv[:, 4].max().item(),
               peak_rss_mib_sum=allv[:, 4].sum().item())
    print(f"step: median {res['step_ms_median_max_rank']:.0f} ms (slowest rank); per step, all ranks: "
          f"user {res['user_s_per_step']:.1f} s, sys {res['sys_s_per_step']:.1f} s, minflt {res['minflt_per_step']:,.0f}; "
          f"peak RSS {res['peak_rss_mib_max_rank']:.0f} MiB per rank (max), {res['peak_rss_mib_sum'] / 1024:.0f} GiB all ranks")
    if args.json:
        with open(args.json, "w") as f:
            json.dump(res, f, indent=1)
dist.destroy_process_group()
