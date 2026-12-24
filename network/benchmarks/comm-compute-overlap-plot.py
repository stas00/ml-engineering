#!/usr/bin/env python

"""
Draws the figures of comm-compute-overlap-bench.py's results in network/exposed-communication.md: each run's overlapped
step as a horizontal bar of its forward and backward compute alone, with the communication exposed in each phase and
after the optimizer step stacked after the phase it belongs to.

Each figure only puts together runs of the same model with the same tokens and sequence length, so that every bar
of a figure does the same work. Where the compute alone is the same in every row, each bar is labeled with its
compute slowdown, and where it differs, as between two schemes, with its overlapped step, which is what decides
between them.

The numbers are the medians the benchmark printed, in ms: the compute alone and the exposed communication of
forward and backward, the exposed post-step all_gather of ZeRO-1 and ZeRO-2, and the step's compute alone and
overlapped time, which the benchmark measures separately from the phases, so the segments of a bar can add up to
slightly more or less than its label.

Usage:

    python comm-compute-overlap-plot.py [--out-dir images]

Requires matplotlib.
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

SEGMENTS = (
    ("Forward compute", "#1f5fa8"),
    ("Forward exposed comm", "#e8590c"),
    ("Backward compute", "#74a9e0"),
    ("Backward exposed comm", "#f5a26b"),
    ("Post-step all_gather", "#a33a00"),
)

# row: label, forward compute, forward exposed, backward compute, backward exposed, post-step exposed,
#      step compute alone, step overlapped[, the compute slowdown the benchmark printed, where the ms above round to
#      a different one]
FIGURES = {
    "dp-seqlen32768": dict(
        gpu="8xb300",
        title="Data-parallel patterns, 32Ki tokens per GPU",
        subtitle="8x B300, 32 layers of Llama-3.1-8B, 32Ki tokens per GPU in sequences of 32Ki",
        label="slowdown",
        rows=[
            ("fsdp (ZeRO-2 mode)", 597.28, 13.35, 2118.94, 23.28, 0, 2716.14, 2738.14),
            ("fsdp", 595.12, 13.14, 2119.19, 28.21, 0, 2714.59, 2742.90),
            ("fsdp separate_rs_group=1", 590.18, 13.80, 2104.02, 34.15, 0, 2693.84, 2728.45),
            ("ds-zero2 overlap_comm=1", 592.40, 0, 2105.93, 42.45, 23.06, 2700.14, 2736.56),
            ("ddp", 602.58, 0, 2156.10, 72.24, 0, 2754.94, 2808.35),
            ("ds-zero2", 583.36, 0, 2064.84, 60.57, 22.26, 2647.36, 2704.07),
            ("ds-zero3", 577.80, 27.46, 2064.41, 51.55, 0, 2640.16, 2697.85),
        ]),
    "dp-1-vs-4-nodes-seqlen32768": dict(
        gpu="8xb300",
        title="Data-parallel patterns over 1 and 4 nodes, 32Ki tokens per GPU",
        subtitle="8x B300 nodes, 32 layers of Llama-3.1-8B, 32Ki tokens per GPU in sequences of 32Ki, from separate jobs",
        label="slowdown", pairs=True,
        rows=[
            ("fsdp (ZeRO-2 mode), 1 node", 597.28, 13.35, 2118.94, 23.28, 0, 2716.14, 2738.14),
            ("fsdp (ZeRO-2 mode), 4 nodes", 604.49, 20.03, 2156.21, 32.22, 0, 2759.36, 2792.09),
            ("ds-zero2 overlap_comm=1, 1 node", 592.40, 0, 2105.93, 42.45, 23.06, 2700.14, 2736.56),
            ("ds-zero2 overlap_comm=1, 4 nodes", 607.84, 0, 2158.17, 64.31, 25.54, 2766.38, 2806.53),
            ("fsdp, 1 node", 595.12, 13.14, 2119.19, 28.21, 0, 2714.59, 2742.90),
            ("fsdp, 4 nodes", 601.40, 18.72, 2158.78, 35.04, 0, 2758.94, 2799.89),
            ("fsdp separate_rs_group=1, 1 node", 590.18, 13.80, 2104.02, 34.15, 0, 2693.84, 2728.45),
            ("fsdp separate_rs_group=1, 4 nodes", 604.64, 18.73, 2157.75, 37.58, 0, 2761.83, 2804.37),
            ("ds-zero2, 1 node", 583.36, 0, 2064.84, 60.57, 22.26, 2647.36, 2704.07),
            ("ds-zero2, 4 nodes", 607.11, 0, 2158.74, 84.80, 24.12, 2765.08, 2833.06),
            ("ds-zero3, 1 node", 577.80, 27.46, 2064.41, 51.55, 0, 2640.16, 2697.85),
            ("ds-zero3, 4 nodes", 605.60, 34.27, 2150.45, 70.66, 0, 2754.81, 2832.46),
            ("ddp, 1 node", 602.58, 0, 2156.10, 72.24, 0, 2754.94, 2808.35),
            ("ddp, 4 nodes", 602.42, 0, 2152.68, 141.64, 0, 2754.43, 2851.87),
        ]),
    "dp-seqlen65536": dict(
        gpu="8xb300",
        title="Data-parallel patterns, 64Ki tokens per GPU",
        subtitle="8x B300, 32 layers of Llama-3.1-8B, 64Ki tokens per GPU in sequences of 64Ki",
        label="slowdown",
        rows=[
            ("fsdp (ZeRO-2 mode)", 1599.09, 8.49, 5875.20, 21.44, 0, 7470.73, 7486.36),
            ("fsdp separate_rs_group=1", 1613.71, 12.18, 5938.76, 51.54, 0, 7555.95, 7588.54),
            ("fsdp", 1594.53, 13.83, 5873.89, 47.08, 0, 7471.58, 7506.41),
            ("ds-zero2 overlap_comm=1", 1582.49, 0, 5779.31, 72.90, 23.64, 7352.38, 7388.77),
            ("ds-zero2", 1582.41, 0, 5781.37, 92.18, 24.09, 7363.78, 7410.44),
            ("ddp", 1586.18, 0, 5826.13, 172.81, 0, 7414.83, 7535.25),
            ("ds-zero3", 1586.16, 65.83, 5818.16, 127.20, 0, 7402.20, 7549.66),
        ]),
    "dp-1-vs-4-nodes-seqlen65536": dict(
        gpu="8xb300",
        title="Data-parallel patterns over 1 and 4 nodes, 64Ki tokens per GPU",
        subtitle="8x B300 nodes, 32 layers of Llama-3.1-8B, 64Ki tokens per GPU in sequences of 64Ki, from separate jobs",
        label="slowdown", pairs=True,
        rows=[
            ("fsdp (ZeRO-2 mode), 1 node", 1599.09, 8.49, 5875.20, 21.44, 0, 7470.73, 7486.36),
            ("fsdp (ZeRO-2 mode), 4 nodes", 1618.82, 10.67, 5955.94, 48.04, 0, 7575.39, 7597.81),
            ("fsdp separate_rs_group=1, 1 node", 1613.71, 12.18, 5938.76, 51.54, 0, 7555.95, 7588.54),
            ("fsdp separate_rs_group=1, 4 nodes", 1617.93, 12.18, 5944.60, 61.36, 0, 7563.49, 7598.08),
            ("ds-zero2 overlap_comm=1, 1 node", 1582.49, 0, 5779.31, 72.90, 23.64, 7352.38, 7388.77),
            ("ds-zero2 overlap_comm=1, 4 nodes", 1611.47, 0, 5938.42, 125.45, 25.95, 7549.71, 7585.89),
            ("fsdp, 1 node", 1594.53, 13.83, 5873.89, 47.08, 0, 7471.58, 7506.41),
            ("fsdp, 4 nodes", 1615.29, 12.74, 5937.23, 68.79, 0, 7554.27, 7599.43),
            ("ds-zero2, 1 node", 1582.41, 0, 5781.37, 92.18, 24.09, 7363.78, 7410.44),
            ("ds-zero2, 4 nodes", 1615.90, 0, 5956.26, 138.22, 26.25, 7573.59, 7634.34),
            ("ds-zero3, 1 node", 1586.16, 65.83, 5818.16, 127.20, 0, 7402.20, 7549.66),
            ("ds-zero3, 4 nodes", 1612.36, 149.73, 5926.42, 171.31, 0, 7535.46, 7786.33),
            ("ddp, 1 node", 1586.18, 0, 5826.13, 172.81, 0, 7414.83, 7535.25),
            ("ddp, 4 nodes", 1616.25, 0, 5929.04, 683.59, 0, 7543.64, 8117.62),
        ]),
    "tp-sp-megatron": dict(
        gpu="8xb300",
        title="Tensor parallelism, with and without Megatron-LM's sequence parallelism",
        subtitle="8x B300, 32 layers of Llama-3.1-8B, tp=8, the tokens per group in one sequence",
        label="step", pairs=True,
        rows=[
            ("tp, 8Ki tokens", 17.49, 17.46, 55.59, 27.22, 0, 73.13, 117.76),
            ("sp-megatron, 8Ki tokens", 14.77, 17.89, 48.54, 34.33, 0, 63.30, 115.55),
            ("tp, 16Ki tokens", 34.51, 24.49, 123.42, 30.24, 0, 158.01, 212.65),
            ("sp-megatron, 16Ki tokens", 28.97, 26.59, 109.40, 45.78, 0, 138.37, 210.76),
            ("tp, 32Ki tokens", 79.67, 41.11, 293.71, 53.20, 0, 372.61, 467.69),
            ("sp-megatron, 32Ki tokens", 68.45, 46.66, 268.22, 77.69, 0, 336.54, 460.91),
            ("tp, 64Ki tokens", 210.44, 70.51, 789.78, 112.09, 0, 998.68, 1182.91),
            ("sp-megatron, 64Ki tokens", 189.13, 80.11, 739.86, 152.37, 0, 929.83, 1161.05),
        ]),
    "sp-ulysses-cp-rsa": dict(
        gpu="8xb300",
        title="One sequence split over 8 GPUs: DeepSpeed Ulysses and ring attention",
        subtitle="8x B300, 32 layers of Llama-3.1-8B, sp=8 or cp=8, one sequence per group",
        label="step", pairs=True,
        rows=[
            ("sp-ulysses, sequence of 16Ki", 30.11, 4.82, 108.91, 6.68, 0, 139.03, 150.45),
            ("cp-rsa, sequence of 16Ki", 42.51, 10.03, 135.03, 29.00, 0, 177.22, 216.68),
            ("sp-ulysses, sequence of 32Ki", 70.50, 6.54, 266.27, 9.34, 0, 336.41, 352.91),
            ("cp-rsa, sequence of 32Ki", 92.83, 9.94, 314.52, 26.92, 0, 405.43, 444.19),
            ("sp-ulysses, sequence of 64Ki", 190.78, 9.62, 741.22, 17.46, 0, 931.99, 958.99),
            ("cp-rsa, sequence of 64Ki", 233.85, 3.55, 829.63, 27.41, 0, 1062.65, 1093.09),
            ("sp-ulysses, sequence of 128Ki", 580.37, 20.02, 2281.93, 38.36, 0, 2858.68, 2919.42),
            ("cp-rsa, sequence of 128Ki", 651.06, 14.57, 2425.02, 58.55, 0, 3075.73, 3144.72),
        ]),
    "ep-qwen3-30b-a3b": dict(
        gpu="8xb300",
        title="Expert parallelism, Qwen3-30B-A3B, with 1 and 2 micro-batches",
        subtitle="8x B300, 32 layers, ep=8, the tokens per GPU in sequences of half the tokens",
        label="step", pairs=True,
        rows=[
            ("32Ki tokens, 1 micro-batch", 311.78, 85.47, 995.62, 189.13, 0, 1307.09, 1581.81),
            ("32Ki tokens, 2 micro-batches", 307.66, 31.57, 995.82, 79.67, 0, 1303.20, 1413.53),
            ("64Ki tokens, 1 micro-batch", 805.14, 174.68, 2765.27, 384.63, 0, 3568.35, 4129.72),
            ("64Ki tokens, 2 micro-batches", 793.22, 64.85, 2760.25, 140.41, 0, 3553.52, 3758.73),
        ]),
    "ep-mixtral-8x7b": dict(
        gpu="8xb300",
        title="Expert parallelism, Mixtral-8x7B, with 1 and 2 micro-batches",
        subtitle="8x B300, 32 layers, ep=8, the tokens per GPU in sequences of half the tokens",
        label="step", pairs=True,
        rows=[
            ("32Ki tokens, 1 micro-batch", 879.60, 52.17, 2925.71, 113.48, 0, 3805.13, 3974.50),
            ("32Ki tokens, 2 micro-batches", 867.79, 26.88, 2890.49, 66.82, 0, 3758.28, 3850.17),
            ("64Ki tokens, 1 micro-batch", 1935.20, 144.45, 6964.45, 193.37, 0, 8893.15, 9237.29),
            ("64Ki tokens, 2 micro-batches", 1917.67, 78.29, 6651.18, 132.38, 0, 8561.67, 8779.37),
        ]),
    "ep-1-vs-4-nodes": dict(
        gpu="8xb300",
        title="Expert parallelism, Qwen3-30B-A3B, over 1 and 4 nodes",
        subtitle="ep=8 over 1 8x B300 node and ep=32 over 4, 32 layers, the tokens per GPU in sequences of half "
                 "the tokens",
        label="step", pairs=True,
        rows=[
            ("32Ki tokens, 1 micro-batch, 1 node", 311.78, 85.47, 995.62, 189.13, 0, 1307.09, 1581.81),
            ("32Ki tokens, 1 micro-batch, 4 nodes", 312.09, 546.20, 1002.44, 1008.50, 0, 1315.40, 2868.92),
            ("32Ki tokens, 2 micro-batches, 1 node", 307.66, 31.57, 995.82, 79.67, 0, 1303.20, 1413.53),
            ("32Ki tokens, 2 micro-batches, 4 nodes", 308.17, 384.55, 1003.06, 522.12, 0, 1310.91, 2217.74),
            ("64Ki tokens, 1 micro-batch, 1 node", 805.14, 174.68, 2765.27, 384.63, 0, 3568.35, 4129.72),
            ("64Ki tokens, 1 micro-batch, 4 nodes", 810.01, 1225.38, 2789.77, 2417.61, 0, 3602.12, 7239.52),
            ("64Ki tokens, 2 micro-batches, 1 node", 793.22, 64.85, 2760.25, 140.41, 0, 3553.52, 3758.73),
            ("64Ki tokens, 2 micro-batches, 4 nodes", 799.08, 617.68, 2785.16, 801.07, 0, 3585.86, 5002.59),
        ]),
}

def draw(name, fig_def, out_dir):
    rows, pairs = fig_def["rows"], fig_def.get("pairs", False)
    # a gap between pairs, so that each pair reads as one comparison
    ys, y = [], 0.0
    for i in range(len(rows)):
        if pairs and i and i % 2 == 0:
            y += 0.5
        ys.append(y)
        y += 1
    fig, ax = plt.subplots(figsize=(10, 1.2 + 0.42 * y))
    widest = 0
    for (label, *v), y in zip(rows, ys):
        segments, step, overlapped = v[:5], v[5], v[6]
        slowdown = v[7] if len(v) > 7 else 100 * (overlapped - step) / step
        left = 0
        for value, (_, color) in zip(segments, SEGMENTS):
            if value:
                ax.barh(y, value, left=left, color=color, height=0.75, edgecolor="white", linewidth=0.5)
                left += value
        widest = max(widest, left)
        text = f"+{slowdown:.1f}%" if fig_def["label"] == "slowdown" else f"{overlapped:.2f}ms"
        ax.text(left, y, f" {text}", va="center", fontsize=8)
    ax.set_yticks(ys, [r[0] for r in rows], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, widest * 1.12)
    ax.set_xlabel("ms", fontsize=8)
    ax.tick_params(axis="x", labelsize=8)
    ax.grid(axis="x", linewidth=0.3)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    what = ("compute slowdown" if fig_def["label"] == "slowdown" else "overlapped step")
    ax.set_title(f"{fig_def['title']}\n{fig_def['subtitle']} - each bar labeled with its {what}",
                 fontsize=9, loc="left")
    used = {i for r in rows for i, value in enumerate(r[1:6]) if value}
    fig.tight_layout()
    fig.legend(handles=[Patch(color=color, label=label) for i, (label, color) in enumerate(SEGMENTS) if i in used],
               fontsize=7, ncol=len(used), loc="upper center", bbox_to_anchor=(0.5, 0), frameon=False)
    path = out_dir / f"comm-compute-overlap-{name}-{fig_def.get('gpu', '8xb300')}.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {path}")

def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--out-dir", default=Path(__file__).parent / "images", type=Path, help="where to save the PNGs")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, fig_def in FIGURES.items():
        draw(name, fig_def, args.out_dir)

if __name__ == "__main__":
    main()
