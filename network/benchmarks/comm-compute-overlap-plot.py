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
        title="Tensor parallelism, with and without Megatron-LM's sequence parallelism",
        subtitle="8x B200, 32 layers of Llama-3.1-8B, tp=8, the tokens per group in one sequence",
        label="step", pairs=True,
        rows=[
            ("tp, 8Ki tokens", 18.92, 17.73, 38.92, 11.55, 0, 57.73, 87.14),
            ("sp-megatron, 8Ki tokens", 16.14, 17.98, 35.02, 17.96, 0, 51.12, 87.10),
            ("tp, 16Ki tokens", 37.52, 24.74, 90.51, 12.71, 0, 127.77, 165.50),
            ("sp-megatron, 16Ki tokens", 32.16, 26.61, 82.04, 25.75, 0, 113.76, 166.55),
            ("tp, 32Ki tokens", 88.51, 42.98, 215.54, 25.23, 0, 303.58, 372.27),
            ("sp-megatron, 32Ki tokens", 77.06, 47.46, 202.62, 45.69, 0, 278.79, 372.67),
        ]),
    "sp-ulysses-cp-rsa": dict(
        title="One sequence split over 8 GPUs: DeepSpeed Ulysses and ring attention",
        subtitle="8x B200, 32 layers of Llama-3.1-8B, sp=8 or cp=8, one sequence per group",
        label="step", pairs=True,
        rows=[
            ("sp-ulysses, sequence of 16Ki", 33.00, 4.82, 80.54, 5.72, 0, 113.33, 124.04),
            ("cp-rsa, sequence of 16Ki", 46.03, 9.60, 98.32, 20.56, 0, 143.54, 174.44),
            ("sp-ulysses, sequence of 32Ki", 80.08, 8.29, 197.65, 4.49, 0, 276.71, 290.73),
            ("cp-rsa, sequence of 32Ki", 101.41, 9.18, 230.73, 21.10, 0, 330.20, 362.26),
            ("sp-ulysses, sequence of 64Ki", 214.41, 11.65, 555.95, 12.06, 0, 769.76, 794.09),
            ("cp-rsa, sequence of 64Ki", 261.47, 2.69, 613.03, 36.93, 0, 871.12, 912.78),
        ]),
    "ep-qwen3-30b-a3b": dict(
        title="Expert parallelism, Qwen3-30B-A3B, with 1 and 2 micro-batches",
        subtitle="8x B200, 32 layers, ep=8, the tokens per GPU in sequences of half the tokens",
        label="step", pairs=True,
        rows=[
            ("4Ki tokens, 1 micro-batch", 33.07, 15.25, 54.87, 14.19, 0, 87.91, 117.36),
            ("4Ki tokens, 2 micro-batches", 36.31, 4.92, 58.19, 7.98, 0, 94.47, 107.38),
            ("8Ki tokens, 1 micro-batch", 65.52, 27.91, 118.21, 24.46, 0, 183.46, 236.10),
            ("8Ki tokens, 2 micro-batches", 68.14, 8.48, 121.82, 13.07, 0, 189.90, 211.75),
            ("16Ki tokens, 1 micro-batch", 143.82, 49.83, 274.07, 50.55, 0, 417.47, 518.12),
            ("16Ki tokens, 2 micro-batches", 144.82, 18.59, 276.73, 22.94, 0, 421.25, 462.87),
        ]),
    "ep-mixtral-8x7b": dict(
        title="Expert parallelism, Mixtral-8x7B, with 1 and 2 micro-batches",
        subtitle="8x B200, 32 layers, ep=8, the tokens per GPU in sequences of half the tokens",
        label="step", pairs=True,
        rows=[
            ("4Ki tokens, 1 micro-batch", 100.84, 9.20, 222.62, 6.67, 0, 323.08, 339.12),
            ("4Ki tokens, 2 micro-batches", 103.25, 3.35, 225.48, 4.19, 0, 328.76, 336.15),
            ("8Ki tokens, 1 micro-batch", 204.98, 15.77, 457.01, 16.54, 0, 660.27, 694.29),
            ("8Ki tokens, 2 micro-batches", 209.11, 6.64, 464.73, 11.08, 0, 673.45, 691.69),
        ]),
    "ep-1-vs-4-nodes": dict(
        title="Expert parallelism, Qwen3-30B-A3B, over 1 and 4 nodes",
        subtitle="ep=8 over 1 8x B200 node and ep=32 over 4, from separate jobs, 32 layers, the tokens per GPU in "
                 "sequences of half the tokens",
        label="step", pairs=True,
        rows=[
            ("4Ki tokens, 1 micro-batch, 1 node", 33.07, 15.25, 54.87, 14.19, 0, 87.91, 117.36),
            ("4Ki tokens, 1 micro-batch, 4 nodes", 33.05, 152.14, 55.07, 151.22, 0, 88.06, 391.41),
            ("4Ki tokens, 2 micro-batches, 1 node", 36.31, 4.92, 58.19, 7.98, 0, 94.47, 107.38),
            ("4Ki tokens, 2 micro-batches, 4 nodes", 36.20, 136.36, 57.70, 117.84, 0, 93.83, 348.03),
            ("8Ki tokens, 1 micro-batch, 1 node", 65.52, 27.91, 118.21, 24.46, 0, 183.46, 236.10),
            ("8Ki tokens, 1 micro-batch, 4 nodes", 65.65, 291.45, 118.40, 284.93, 0, 183.73, 760.32),
            ("8Ki tokens, 2 micro-batches, 1 node", 68.14, 8.48, 121.82, 13.07, 0, 189.90, 211.75),
            ("8Ki tokens, 2 micro-batches, 4 nodes", 68.05, 264.12, 121.66, 219.02, 0, 189.60, 672.77),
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
    path = out_dir / f"comm-compute-overlap-{name}-{fig_def.get('gpu', '8xb200')}.png"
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
