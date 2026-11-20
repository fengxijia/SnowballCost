#!/usr/bin/env python3
"""Hardware comparison: Qwen3.5-397B-A17B-FP8 anchor cell on A800 vs H800.

Same model, same engine (vLLM), same cell parameters (p_elephant=0.01,
elephant_output_ratio=0.5, N=1000); only the GPU type differs.

The two cells drew different numbers of elephant requests, so the comparison is
directional.

Usage:
    python plots/plot_hardware_compare.py --cell A800=<dir> --cell H800=<dir> \
        --tag p0.010_l0.500 --out-dir figs
"""
from __future__ import annotations
import argparse, json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

matplotlib.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "Liberation Serif", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 17, "axes.labelsize": 18, "axes.labelweight": "bold",
    "axes.titlesize": 18, "axes.titleweight": "bold",
    "xtick.labelsize": 16, "ytick.labelsize": 16, "legend.fontsize": 15,
    "axes.linewidth": 1.1, "savefig.dpi": 600,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})

COLORS = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd"]


def load_anchor(client_dir: Path, p_l_tag: str) -> dict | None:
    cands = [p for p in client_dir.glob("requests_*.ndjson") if p_l_tag in p.name]
    if not cands:
        return None
    f = cands[0]
    e2e, is_e = [], []
    with f.open() as fh:
        for line in fh:
            r = json.loads(line)
            v = r.get("e2e_c")
            if v is None or v <= 0:
                continue
            e2e.append(v)
            is_e.append(bool(r.get("is_elephant", False)))
    e2e_arr = np.array(e2e)
    is_e_arr = np.array(is_e)
    if e2e_arr.size == 0:
        return None
    return {
        "n_total": len(e2e_arr),
        "n_normal": int((~is_e_arr).sum()),
        "n_elephant": int(is_e_arr.sum()),
        "normal_p99": float(np.percentile(e2e_arr[~is_e_arr], 99)),
        "normal_p95": float(np.percentile(e2e_arr[~is_e_arr], 95)),
        "normal_p50": float(np.percentile(e2e_arr[~is_e_arr], 50)),
        "elephant_p99": float(np.percentile(e2e_arr[is_e_arr], 99)) if is_e_arr.any() else float("nan"),
        "batch_wall_s": float(e2e_arr.max()),
        "rps": float(len(e2e_arr)) / float(e2e_arr.max()),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cell", action="append", required=True, metavar="LABEL=DIR")
    ap.add_argument("--tag", default="p0.010_l0.500", help="substring selecting the cell's ndjson")
    ap.add_argument("--out-dir", default="figs")
    a = ap.parse_args()
    OUT_DIR = Path(a.out_dir); OUT_DIR.mkdir(parents=True, exist_ok=True)
    CELLS = [(c.split("=", 1)[0], COLORS[i % len(COLORS)], Path(c.split("=", 1)[1]), a.tag)
             for i, c in enumerate(a.cell)]
    cells = []
    for label, color, d, tag in CELLS:
        r = load_anchor(d, tag)
        if r is None:
            print(f"[warn] no data for {label}")
            continue
        r.update({"label": label, "color": color})
        cells.append(r)
        print(f"[load] {label}: n_total={r['n_total']} n_ele={r['n_elephant']} normal_p99={r['normal_p99']:.0f}s batch_wall={r['batch_wall_s']:.0f}s rps={r['rps']:.2f}")

    if len(cells) < 2:
        print("[error] need at least two cells")
        return 1

    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.6))
    metrics = [
        ("Normal-user P99 E2E (s)", lambda r: r["normal_p99"]),
        ("Batch wall time (s)", lambda r: r["batch_wall_s"]),
        ("Throughput (req/s)", lambda r: r["rps"]),
    ]
    for ax, (ylabel, getter) in zip(axes, metrics):
        labels = [c["label"] for c in cells]
        values = [getter(c) for c in cells]
        colors = [c["color"] for c in cells]
        ax.bar(labels, values, color=colors, alpha=0.85, edgecolor="black", linewidth=0.7)
        for i, v in enumerate(values):
            ax.text(i, v, f"{v:.1f}" if v < 100 else f"{v:.0f}",
                    ha="center", va="bottom", fontweight="bold", fontsize=11)
        ax.set_ylabel(ylabel)
        ax.set_xlabel("GPU")
        ax.grid(True, axis="y", alpha=0.3, linewidth=0.5)
        for tl in ax.get_xticklabels() + ax.get_yticklabels():
            tl.set_fontweight("bold")

    # fig.suptitle removed
    fig.tight_layout()
    pdf_out = OUT_DIR / "hardware_a800_vs_h800.pdf"
    png_out = OUT_DIR / "hardware_a800_vs_h800.png"
    fig.savefig(pdf_out, bbox_inches="tight")
    fig.savefig(png_out, bbox_inches="tight")
    plt.close(fig)
    print(f"[write] {pdf_out}")
    print(f"[write] {png_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
