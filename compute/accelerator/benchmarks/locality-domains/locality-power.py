#!/usr/bin/env python3
"""Power and SM clock of each POWER_WINDOW printed by the locality-domain programs.

Usage: locality-power.py smi.csv bench.txt [gpu index, default 0]

smi.csv is nvidia-smi's output sampled while the program ran:
  nvidia-smi --query-gpu=timestamp,index,power.draw,clocks.sm --format=csv,noheader -lms 100 > smi.csv
Prints, per case, the median power and SM clock over its window (skipping its first 0.3 s, while the clock settles)
and the 3 s rate that locality-kernels-bench and locality-decode-bench print for it.
nvidia-smi writes the node's local time: run this on the node, or with TZ set to the node's time zone (e.g. TZ=UTC).
"""
import datetime as dt, re, statistics as st, sys

smi_path, bench_path = sys.argv[1], sys.argv[2]
gpu = int(sys.argv[3]) if len(sys.argv) > 3 else 0
samples = []
for l in open(smi_path):
    f = [x.strip() for x in l.split(",")]
    if len(f) < 4 or int(f[1]) != gpu: continue
    # nvidia-smi prints local time; the program prints Unix time
    t = dt.datetime.strptime(f[0], "%Y/%m/%d %H:%M:%S.%f").astimezone().timestamp()
    samples.append((t, float(f[2].split()[0]), float(f[3].split()[0])))
rates = {}
for l in open(bench_path):
    m = re.match(r"RESULT (\S+) (\S+) (TFLOPS_3s|GBps_3s|tokps_3s) ([\d.]+)", l)
    if m: rates[f"{m[1]}_{m[2]}"] = f"{m[4]} {m[3][:-3]}"
print(f"{'case':<36} {'W':>6} {'SM MHz':>7}  3 s rate")
for l in open(bench_path):
    m = re.match(r"POWER_WINDOW (\S+) ([\d.]+) ([\d.]+) \d+", l)
    if not m: continue
    a, b = float(m[2]) + 0.3, float(m[3])
    w = [(p, c) for t, p, c in samples if a <= t <= b]
    if not w: print(f"{m[1]:<36} no nvidia-smi samples in this window (time zone? see the top of this file)"); continue
    print(f"{m[1]:<36} {st.median(p for p, c in w):6.1f} {st.median(c for p, c in w):7.0f}  {rates.get(m[1], '')}")
