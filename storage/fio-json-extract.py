#!/bin/env python

#
# usage:
#
# ./fio-json-extract.py fio-json-file.json
#
# The script expects an fio-generated json file as the only input. That is `filename.json` that
# comes from `fio ... --output-format=json --output=filename.json`
#
# The will print out a markdown table of average latency, bandwidth and iops

import io, json, sys

if len(sys.argv) != 2:
    raise ValueError("usage: ./fio-json-extract.py fio-json-file.json")

with open(sys.argv[1], 'r') as f:
    d = json.load(f)

# expects a single job output
job = d['jobs'][0]
# fio writes both 'read' and 'write' stats for every job, so use the one that did I/O
rw_types = [k for k in ("read", "write") if job.get(k, {}).get("io_bytes", 0) > 0]
if len(rw_types) != 1:
    raise ValueError(f"expected I/O in exactly one of read/write, got {rw_types or 'none'} in job {job.get('jobname')!r}")
section = job[rw_types[0]]
# numjobs is set either for the job or globally, and when it's not set at all fio runs 1 job
numjobs = int(job.get('job options', {}).get('numjobs') or d.get('global options', {}).get('numjobs') or 1)

headers = ["lat msec", "bw MiBps", "  IOPS  ", "jobs"]
width = [len(h) for h in headers]

print("| " + " | ".join(headers)  + " |")

print(f"| {'-'*(width[0]-1)}: | {'-'*(width[1]-1)}: | {'-'*(width[2]-1)}: | {'-'*(width[3]-1)}: | ")

print(f"| {section['lat_ns']['mean']/10**6:{width[0]}.1f} | {section['bw_bytes']/2**20:{width[1]}.1f} | {int(section['iops']):{width[2]}d} | {numjobs:{width[3]}d} |")
