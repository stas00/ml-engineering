#!/usr/bin/env python3
"""
How much Python's garbage collector, running at different steps on different ranks, slows a data-parallel training step,
and how much collecting on every rank at the same step gives back.

Training: a Llama-3.1-8B-shaped model without its output layer, random weights and tokens, the mean square of the last
hidden state as the loss, FSDP2 (ZeRO-3 mode), bf16 compute and gradient reduction, full activation checkpointing, one
sequence of --seq tokens per GPU, AdamW.

Python work: in every step each rank builds records with reference cycles, --churn of them on rank 0, rising to
--churn * (1 + --spread) on the last rank, and drops them --history steps later. Each rank also holds --heap long-lived
records, a stand-in for a dataset index or a tokenizer, which every full collection has to walk.

--gc auto:           Python decides when to collect.
--gc synced:         gc.disable() after setup, then gc.collect() on every rank every --interval steps (default 50).
--gc synced-freeze:  the same, with gc.freeze() after setup, so that collections skip the objects that already exist.
--tensor-in-ref-cycle:  also puts one GPU tensor per step, the last hidden state (256MiB at 32Ki tokens), in a reference cycle.

Needs PyTorch with FSDP2, transformers and Linux; measured with Python 3.12, PyTorch 2.14 and transformers 5.25.
Nothing is downloaded. A run at the defaults takes about 15 minutes on B300 and 30 on H200.

  torchrun --nproc_per_node=8 gc-straggler-bench.py --gc auto --json auto.json
  torchrun --nproc_per_node=8 gc-straggler-bench.py --gc synced --interval 50 --json synced-50.json
  torchrun --nproc_per_node=8 gc-straggler-bench.py --gc synced --interval 1 --json synced-1.json
  torchrun --nproc_per_node=8 gc-straggler-bench.py --gc synced-freeze --interval 50 --json synced-freeze-50.json
  torchrun --nproc_per_node=8 gc-straggler-bench.py --gc synced-freeze --interval 1 --json synced-freeze-1.json

To measure the GPU memory that such garbage holds, add --tensor-in-ref-cycle to each, e.g.:

  torchrun --nproc_per_node=8 gc-straggler-bench.py --gc auto --tensor-in-ref-cycle --json auto-tensor.json

These are for one node with 8 GPUs. For 16 or 32 ranks run the same command on each of 2 or 4 nodes, with torchrun's
--nnodes=2 or 4, --node_rank=0, 1, ... and --master_addr before the script's name.

It prints a summary, and saves it with every rank's steps in the --json file. The first --warmup steps are left out of the
summary's step and collection times, but not of the file; leave them out of the memory figures too.
- Step time: step_ms_mean in the summary, the mean step, each step timed on its slowest rank.
- CPU memory: rss_pre_mib and rss_mib, read in every step before and after the point where a synced collection runs. Take
  each rank's largest value, then the median over the ranks.
- GPU memory: cuda_peak_mib, each step's peak. Take the largest over the steps and ranks.
- Collections: full_gc_ms_median in the summary, for each rank; gc2 is a step's number of full collections.
"""
import argparse, gc, json, os, socket, statistics, sys, time
import torch, torch.distributed as dist
from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy
from transformers import LlamaConfig, LlamaModel
from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding

p = argparse.ArgumentParser()
p.add_argument("--gc", choices=["auto", "synced", "synced-freeze"], required=True)
p.add_argument("--interval", type=int, default=50)
p.add_argument("--steps", type=int, default=300)
p.add_argument("--warmup", type=int, default=10)
p.add_argument("--seq", type=int, default=32768)
p.add_argument("--layers", type=int, default=32)
p.add_argument("--heap", type=int, default=2_000_000)
p.add_argument("--churn", type=int, default=20_000)
p.add_argument("--spread", type=float, default=1.0)
p.add_argument("--history", type=int, default=4)
p.add_argument("--tensor-in-ref-cycle", action="store_true",
               help="also put each step's last_hidden_state into a reference cycle kept --history steps")
p.add_argument("--json", required=True)
args = p.parse_args()

dist.init_process_group("nccl", device_id=torch.device("cuda", int(os.environ["LOCAL_RANK"])))
rank, world = dist.get_rank(), dist.get_world_size()
local = int(os.environ["LOCAL_RANK"])
torch.cuda.set_device(local)
dev = torch.device("cuda", local)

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
opt = torch.optim.AdamW(model.parameters(), lr=1e-5)
ids = torch.randint(0, config.vocab_size, (1, args.seq), device=dev)

heap = [{"i": i, "v": [i]} for i in range(args.heap)]  # long-lived: survives into generation 2
n_churn = int(args.churn * (1 + args.spread * rank / max(world - 1, 1)))
history = []

def churn(step):
    recs = []
    for i in range(n_churn):
        d = {"step": step, "i": i, "meta": [step, i]}
        d["self"] = d
        recs.append(d)
    history.append(recs)
    if len(history) > args.history:
        history.pop(0)

pauses, gc_t0 = [], [0.0]
def on_gc(phase, info):
    if phase == "start":
        gc_t0[0] = time.perf_counter()
    else:
        pauses.append((info["generation"], (time.perf_counter() - gc_t0[0]) * 1e3))
gc.callbacks.append(on_gc)

gc.collect()
if args.gc == "synced-freeze":
    gc.freeze()
if args.gc != "auto":
    gc.disable()

PAGE_MIB = os.sysconf("SC_PAGE_SIZE") / 2**20
def rss_mib():
    with open("/proc/self/statm") as f:
        return int(f.read().split()[1]) * PAGE_MIB

steps = []
total = args.warmup + args.steps
for step in range(total):
    dist.barrier()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    n0 = len(pauses)
    churn(step)
    t_fwd = time.time()
    out = model(input_ids=ids).last_hidden_state
    if args.tensor_in_ref_cycle:
        d = {"step": step, "out": out.detach()}
        d["self"] = d
        history[-1].append(d)
    loss = out.float().pow(2).mean()
    loss.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    rss_pre = rss_mib()
    if args.gc != "auto" and (step + 1) % args.interval == 0:
        gc.collect()
    loss.item()
    t1 = time.perf_counter()
    ps = pauses[n0:]
    steps.append(dict(step=step, ms=(t1 - t0) * 1e3, fwd_start=t_fwd,
                      gc_ms=sum(d for _, d in ps), gc2=sum(1 for g, _ in ps if g == 2),
                      gc2_ms=sum(d for g, d in ps if g == 2),
                      rss_pre_mib=rss_pre, rss_mib=rss_mib(),
                      cuda_alloc_mib=torch.cuda.memory_allocated() / 2**20,
                      cuda_peak_mib=torch.cuda.max_memory_allocated() / 2**20,
                      cuda_reserved_mib=torch.cuda.memory_reserved() / 2**20))
    if rank == 0 and (step < 3 or step % 20 == 0):
        print(f"step {step} {steps[-1]['ms']:.1f}ms gc {steps[-1]['gc_ms']:.1f}ms", flush=True)

mine = dict(rank=rank, host=socket.gethostname(), n_churn=n_churn, steps=steps,
            max_rss_mib=__import__("resource").getrusage(0).ru_maxrss / 1024)
allr = [None] * world
dist.all_gather_object(allr, mine)
if rank == 0:
    meas = slice(args.warmup, total)
    step_ms = [max(r["steps"][s]["ms"] for r in allr) for s in range(total)][meas]
    spread = [(max(r["steps"][s]["fwd_start"] for r in allr) - min(r["steps"][s]["fwd_start"] for r in allr)) * 1e3
              for s in range(total)][meas]
    any_gc2 = [any(r["steps"][s]["gc2"] for r in allr) for s in range(total)][meas]
    q = lambda xs, f: sorted(xs)[min(len(xs) - 1, int(f * len(xs)))]
    summary = dict(
        gc=args.gc, interval=args.interval, world=world, seq=args.seq, layers=args.layers, heap=args.heap,
        churn=args.churn, spread=args.spread, history=args.history, python=sys.version.split()[0],
        torch=torch.__version__, gc_threshold=gc.get_threshold(),
        step_ms_median=statistics.median(step_ms), step_ms_mean=statistics.fmean(step_ms),
        step_ms_p99=q(step_ms, 0.99), step_ms_max=max(step_ms),
        steps_with_full_gc=sum(any_gc2),
        step_ms_median_with_full_gc=statistics.median([m for m, g in zip(step_ms, any_gc2) if g]) if any(any_gc2) else None,
        step_ms_median_without_full_gc=statistics.median([m for m, g in zip(step_ms, any_gc2) if not g]) if not all(any_gc2) else None,
        fwd_start_spread_ms_median=statistics.median(spread), fwd_start_spread_ms_p99=q(spread, 0.99),
        per_rank=[dict(rank=r["rank"], host=r["host"], n_churn=r["n_churn"],
                       full_gcs=sum(s["gc2"] for s in r["steps"][meas]),
                       full_gc_ms_median=statistics.median([s["gc2_ms"] / s["gc2"] for s in r["steps"][meas] if s["gc2"]])
                       if any(s["gc2"] for s in r["steps"][meas]) else None,
                       gc_ms_total=sum(s["gc_ms"] for s in r["steps"][meas]), max_rss_mib=r["max_rss_mib"])
                  for r in allr])
    print(json.dumps({k: v for k, v in summary.items() if k != "per_rank"}, indent=1))
    for r in summary["per_rank"]:
        print(r)
    with open(args.json, "w") as f:
        json.dump(dict(summary=summary, ranks=allr), f)
dist.destroy_process_group()
