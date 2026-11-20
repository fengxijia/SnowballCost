#!/usr/bin/env python3
"""Mixed-workload latency sweeps: normal and elephant E2E CCDFs (Qwen2.5-72B, vLLM, burst).

  ablation_plong_main_compact : one curve per elephant fraction p_ele (appendix figure)
  ablation_eta_main_compact   : one curve per elephant length ratio eta at p_ele = 0.01

Each directory holds requests_*.ndjson files whose names carry _p<p_ele>_l<eta>_.
The first directory that provides a (p_ele, eta) cell wins.

Usage:
    python plots/plot_main_compact.py --plong-dir D1 --plong-dir D2 \
        --eta-dir D3 --eta-dir D4 --out-dir figs
"""
from __future__ import annotations
import argparse, json, re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

matplotlib.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "Liberation Serif", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 15, "axes.labelsize": 16, "axes.labelweight": "bold",
    "xtick.labelsize": 15, "ytick.labelsize": 15, "legend.fontsize": 13,
    "axes.linewidth": 1.1, "savefig.dpi": 600,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})

P_RE = re.compile(r"_p([0-9.]+)_l([0-9.]+)_")


def load_dir(dpath: Path) -> dict:
    out = {}
    if not dpath.is_dir():
        return out
    for f in sorted(dpath.glob("requests_*72B*.ndjson")):
        m = P_RE.search(f.name)
        if not m:
            continue
        p_v, l_v = float(m.group(1)), float(m.group(2))
        ne, ee, nout = [], [], []
        with f.open() as fh:
            for line in fh:
                r = json.loads(line)
                v = r.get("e2e_c")
                if v is None or v <= 0:
                    continue
                if r.get("is_elephant", False):
                    ee.append(v)
                else:
                    ne.append(v)
                    nout.append(r.get("output_len_tokens", 0))
        if len(ne) + len(ee) < 950:
            continue
        if nout and float(np.mean(nout)) < 50:
            continue
        out[(p_v, l_v)] = {"normal": np.array(ne), "elephant": np.array(ee)}
    return out


def ccdf(arr: np.ndarray):
    if arr.size == 0:
        return np.array([]), np.array([])
    sv = np.sort(arr)
    return sv, 1.0 - np.arange(1, len(sv) + 1) / len(sv)


def render(cells: dict, axis: str, title: str, out_name: str) -> None:
    fig, (ax_n, ax_e) = plt.subplots(1, 2, figsize=(6.6, 2.3),
                                     gridspec_kw={"width_ratios": [1, 1], "wspace": 0.34})
    # Sort by sweep axis
    if axis == "p":
        keys = sorted([k for k in cells if abs(k[1] - 1.0) < 1e-6 or abs(k[1] - 0.5) < 1e-6])
        # Prefer l=1.0 set if available (old batches), else fallback
        keys_one = [k for k in keys if abs(k[1] - 1.0) < 1e-6]
        keys = keys_one if keys_one else [k for k in keys if abs(k[1] - 0.5) < 1e-6]
        label_fn = lambda k: rf"$p={k[0]:.3g}$"
    else:  # eta
        keys = sorted([k for k in cells if abs(k[0] - 0.01) < 1e-6 or abs(k[0] - 0.0) < 1e-6])
        label_fn = lambda k: rf"$\eta={k[1]:.2g}$"
    palette = ["#999999", "#0072B2", "#56B4E9", "#009E73", "#D55E00", "#CC79A7", "#E69F00", "#CC0000"]
    for i, key in enumerate(keys):
        color = palette[i % len(palette)]
        c = cells[key]
        nx, ny = ccdf(c["normal"])
        if nx.size:
            ax_n.plot(nx, ny, color=color, linewidth=1.6, label=label_fn(key))
        ex, ey = ccdf(c["elephant"])
        if ex.size:
            ax_e.plot(ex, ey, color=color, linewidth=1.6, marker="o", markersize=3, label=label_fn(key))
    for ax, sub in [(ax_n, "(a) Normal users, E2E"), (ax_e, "(b) Elephants, E2E")]:
        ax.set_xscale("log")
        ax.set_xlabel("E2E latency (s)")
        ax.set_ylabel("CCDF")
        ax.set_ylim(0, 1.0)
        ax.grid(True, which="major", color="#d8dee4", linewidth=0.5)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.legend(loc="lower left", frameon=False, prop={"weight": "bold"}, fontsize=9)
        for tl in ax.get_xticklabels() + ax.get_yticklabels():
            tl.set_fontweight("bold")
        ax.text(0.5, -0.35, sub, transform=ax.transAxes, ha="center", va="top",
                fontsize=14, fontweight="bold")
    # fig.suptitle(title, fontweight="bold", fontsize=15, y=1.05)
    pdf = OUT_DIR / f"{out_name}.pdf"
    png = OUT_DIR / f"{out_name}.png"
    fig.savefig(pdf, bbox_inches="tight")
    fig.savefig(png, bbox_inches="tight")
    plt.close(fig)
    print(f"[write] {pdf}")


def main() -> int:
    global OUT_DIR
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--plong-dir", action="append", default=[])
    ap.add_argument("--eta-dir", action="append", default=[])
    ap.add_argument("--out-dir", default="figs")
    a = ap.parse_args()
    OUT_DIR = Path(a.out_dir); OUT_DIR.mkdir(parents=True, exist_ok=True)
    PLONG_DIRS = [Path(d) for d in a.plong_dir]
    ETA_DIRS = [Path(d) for d in a.eta_dir]
    plong_cells = {}
    for d in PLONG_DIRS:
        for k, v in load_dir(d).items():
            plong_cells.setdefault(k, v)
    eta_cells = {}
    for d in ETA_DIRS:
        for k, v in load_dir(d).items():
            eta_cells.setdefault(k, v)
    render(plong_cells, "p",
           r"Qwen2.5-72B (vLLM TP=4): $p_{\mathrm{ele}}$ sweep E2E CCDFs",
           "ablation_plong_main_compact")
    render(eta_cells, "l",
           r"Qwen2.5-72B (vLLM TP=4): $\eta$ sweep E2E CCDFs",
           "ablation_eta_main_compact")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
