#!/usr/bin/env python
"""
Launch-bound CUDA work, where the CPU's time per op sets the pace: run it under different host allocators
(LD_PRELOAD) and compare.

1. decode: Llama-3.1-8B's shape (random weights, bf16, HF transformers, eager, sdpa) on 1 GPU, batch 1, a 128-token
   prompt, then 256 tokens decoded one at a time with the KV cache - ms per token.
2. tiny ops: forward and backward of a 4-op chain on 1024-element tensors - µs per iteration.
"""
import argparse, json, os, statistics, time
import torch
from transformers import LlamaConfig, LlamaForCausalLM, DynamicCache

p = argparse.ArgumentParser()
p.add_argument("--prompt", type=int, default=128)
p.add_argument("--new-tokens", type=int, default=256)
p.add_argument("--passes", type=int, default=3)
p.add_argument("--tiny-iters", type=int, default=20000)
p.add_argument("--json", default=None)
args = p.parse_args()

def mapped_allocators():
    with open("/proc/self/maps") as f:
        libs = {l.split()[-1] for l in f if "malloc" in l or "jemalloc" in l}
    return sorted(os.path.basename(l) for l in libs) or ["glibc (none preloaded)"]

print(f"allocator: {', '.join(mapped_allocators())}; MALLOC_CONF={os.environ.get('MALLOC_CONF', '')}")
dev = torch.device("cuda", 0)
torch.manual_seed(0)
cfg = LlamaConfig(hidden_size=4096, intermediate_size=14336, num_hidden_layers=32, num_attention_heads=32,
                  num_key_value_heads=8, vocab_size=128256, max_position_embeddings=131072, rope_theta=500000.0,
                  torch_dtype=torch.bfloat16, attn_implementation="sdpa")
with torch.device(dev):
    model = LlamaForCausalLM(cfg).to(torch.bfloat16).eval()
print(f"torch {torch.__version__}, {torch.cuda.get_device_name(dev)}")

@torch.inference_mode()
def decode():
    ids = torch.randint(0, cfg.vocab_size, (1, args.prompt), device=dev)
    cache = DynamicCache()
    out = model(input_ids=ids, past_key_values=cache, use_cache=True)
    nxt = out.logits[:, -1:].argmax(-1)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(args.new_tokens):
        out = model(input_ids=nxt, past_key_values=cache, use_cache=True)
        nxt = out.logits[:, -1:].argmax(-1)
    torch.cuda.synchronize()
    return 1000 * (time.perf_counter() - t0) / args.new_tokens

decode()  # warmup
dec = [decode() for _ in range(args.passes)]
print(f"decode: {statistics.median(dec):.2f} ms/token (passes: {', '.join(f'{d:.2f}' for d in dec)})")

def tiny():
    x = torch.randn(1024, device=dev, requires_grad=True)
    w = torch.randn(1024, device=dev)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(args.tiny_iters):
        y = ((x * w + 1).relu() * x).sum()
        y.backward()
    torch.cuda.synchronize()
    return 1e6 * (time.perf_counter() - t0) / args.tiny_iters

tiny()  # warmup
tin = [tiny() for _ in range(args.passes)]
print(f"tiny ops: {statistics.median(tin):.2f} us/iteration (passes: {', '.join(f'{t:.2f}' for t in tin)})")
if args.json:
    with open(args.json, "w") as f:
        json.dump(dict(allocator=mapped_allocators(), malloc_conf=os.environ.get("MALLOC_CONF", ""),
                       decode_ms_per_token=dec, tiny_us_per_iter=tin), f, indent=1)
