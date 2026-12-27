#!/usr/bin/env python
"""
A data loader whose workers do what SPDL's case 1 describes (facebookresearch.github.io/spdl, "jemalloc settings in
three loaders"): each item is ~2 MB decompressed, augmented and collated into batches of 64, by 12 workers. No GPU.
Run it under different host allocators (LD_PRELOAD) and compare.

Prints: the allocator libraries mapped into the process, the batch time (median over the batches after the warmup),
the loader's throughput, and the CPU time, page faults and peak RSS of the main process and of the workers.
"""
import argparse, json, os, resource, statistics, sys, time, zlib
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

p = argparse.ArgumentParser()
p.add_argument("--workers", type=int, default=12)
p.add_argument("--batch-size", type=int, default=64)
p.add_argument("--batches", type=int, default=200)
p.add_argument("--warmup", type=int, default=10)
p.add_argument("--distinct-items", type=int, default=256)
p.add_argument("--json", default=None)
args = p.parse_args()

H = W = 836  # 836x836x3 uint8 = 2.10 MB per item
CROP = 768

def make_item(seed):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:H, 0:W]
    img = ((x * (seed % 7 + 1) + y * (seed % 5 + 1)) % 256).astype(np.uint8)[..., None].repeat(3, axis=2)
    img = img + rng.integers(0, 16, size=img.shape, dtype=np.uint8)  # some noise so zlib has work to do
    return zlib.compress(img.tobytes(), 6)

class Items(Dataset):
    def __init__(self):
        self.blobs = [make_item(i) for i in range(args.distinct_items)]
    def __len__(self):
        return args.batches * args.batch_size
    def __getitem__(self, i):
        img = np.frombuffer(zlib.decompress(self.blobs[i % len(self.blobs)]), dtype=np.uint8).reshape(H, W, 3)
        rng = np.random.default_rng(i)
        t, l = rng.integers(0, H - CROP), rng.integers(0, W - CROP)
        img = img[t:t + CROP, l:l + CROP]
        if i % 2:
            img = img[:, ::-1]
        img = np.ascontiguousarray(img).astype(np.float32) / 255.0  # a 7 MB float copy, as normalization makes
        return torch.from_numpy(img).permute(2, 0, 1)

def mapped_allocators():
    with open("/proc/self/maps") as f:
        libs = {l.split()[-1] for l in f if "malloc" in l or "jemalloc" in l}
    return sorted(os.path.basename(l) for l in libs) or ["glibc (none preloaded)"]

def usage(who):
    r = resource.getrusage(who)
    return dict(user_s=r.ru_utime, sys_s=r.ru_stime, minflt=r.ru_minflt, majflt=r.ru_majflt, maxrss_mib=r.ru_maxrss / 1024)

ds = Items()
print(f"allocator: {', '.join(mapped_allocators())}; MALLOC_CONF={os.environ.get('MALLOC_CONF', '')}")
print(f"torch {torch.__version__}, workers {args.workers}, batch {args.batch_size} x {CROP}x{CROP}x3, {args.batches} batches")
self0 = usage(resource.RUSAGE_SELF)
# fork: Python 3.14's default forkserver would re-run this script in each worker, and RUSAGE_CHILDREN
# below counts only workers that are this process's children
dl = DataLoader(ds, batch_size=args.batch_size, num_workers=args.workers, shuffle=False,
                multiprocessing_context="fork" if args.workers else None)
times, t0 = [], time.perf_counter()
start = t0
for n, batch in enumerate(dl):
    batch.sum()  # touch the batch, as a training step would copy it
    now = time.perf_counter()
    times.append(now - t0)
    t0 = now
    if n == args.warmup - 1:
        start = now
total = time.perf_counter() - start
del dl  # the workers exit, so RUSAGE_CHILDREN covers them
kids = usage(resource.RUSAGE_CHILDREN)
selfu = {k: v - self0[k] if k != "maxrss_mib" else v for k, v in usage(resource.RUSAGE_SELF).items()}
steady = times[args.warmup:]
res = dict(allocator=mapped_allocators(), malloc_conf=os.environ.get("MALLOC_CONF", ""),
           batch_ms_median=1000 * statistics.median(steady), batch_ms_p90=1000 * sorted(steady)[int(0.9 * len(steady))],
           items_per_s=len(steady) * args.batch_size / total, main=selfu, workers=kids)
print(f"batch: median {res['batch_ms_median']:.1f} ms, p90 {res['batch_ms_p90']:.1f} ms, {res['items_per_s']:.0f} items/s")
for who in ("main", "workers"):
    u = res[who]
    print(f"{who:8s} user {u['user_s']:8.1f} s  sys {u['sys_s']:7.1f} s  minflt {u['minflt']:>11,}  "
          f"peak RSS {u['maxrss_mib']:8.0f} MiB{' (largest worker)' if who == 'workers' else ''}")
if args.json:
    with open(args.json, "w") as f:
        json.dump(res, f, indent=1)
