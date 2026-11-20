#!/usr/bin/env python3
"""Fig. 4 with two panels: vLLM system dynamics under 1% elephant requests, Qwen2.5-72B-Instruct, TP=8.
(a) burst launch, 1,000 requests at t=0; (b) Poisson arrival, 1 req/s for 900 s (Table 4 cell).
Each panel: active normal and elephant requests (left axis) and KV cache usage (right axis).
Run: python plots/plot_kv_panel.py --burst-requests REQ_B --burst-kv KV_B --poisson-requests REQ_P --poisson-kv KV_P --out OUT"""
import csv, json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

import argparse
_ap = argparse.ArgumentParser(description="Figure 4: burst and Poisson system dynamics")
for k in ("burst", "poisson"):
    _ap.add_argument(f"--{k}-requests", required=True); _ap.add_argument(f"--{k}-kv", required=True)
_ap.add_argument("--out", required=True)
_a = _ap.parse_args()
CELLS = {k: (Path(getattr(_a, f"{k}_requests")), Path(getattr(_a, f"{k}_kv"))) for k in ("burst", "poisson")}
plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "DejaVu Serif"],
    "font.weight": "bold", "axes.labelweight": "bold", "font.size": 14, "axes.labelsize": 15.5,
    "xtick.labelsize": 13, "ytick.labelsize": 13, "lines.linewidth": 2.0, "axes.linewidth": 1.1, "savefig.dpi": 300})
C_KV, C_NORM, C_ELE = "#C1362F", "#3A7CA5", "#E8792B"

def load(kind):
    req_path, kv_path = CELLS[kind]
    t, kv = [], []
    for r in csv.DictReader(open(kv_path)):
        if r["kv_cache_usage"] == "nan": continue
        t.append(float(r["t"])); kv.append(float(r["kv_cache_usage"]) * 100.0)
    t, kv = np.asarray(t), np.asarray(kv)
    rows = [json.loads(l) for l in open(req_path)]
    arr = {k: np.array([r.get("arrival_time", 0.0) or 0.0 for r in rows if bool(r["is_elephant"]) == k]) for k in (False, True)}
    fin = {k: np.array([(r.get("arrival_time", 0.0) or 0.0) + r["e2e_c"] for r in rows if bool(r["is_elephant"]) == k]) for k in (False, True)}
    # align the KV clock to the client clock at the first nonzero KV sample
    t0 = t[np.argmax(kv > 0.1)] - min(arr[False].min(), arr[True].min() if len(arr[True]) else 1e9)
    trel = t - t0; keep = trel >= 0
    trel, kv = trel[keep], kv[keep]
    act = {k: np.array([np.sum((arr[k] <= x) & (fin[k] > x)) for x in trel]) for k in (False, True)}
    return trel, kv, act, fin, arr

fig, axes = plt.subplots(1, 2, figsize=(10.8, 2.8))
for ax1, kind, tag in zip(axes, ("burst", "poisson"), ("(a) Burst, 1,000 requests at once", "(b) Poisson, 1 req/s for 900 s")):
    trel, kv, act, fin, arr = load(kind)
    ax1.set_xscale("log"); ax1.set_xlim(1, trel[-1] * 1.15)
    ax1.fill_between(trel, 0, act[False], color=C_NORM, alpha=0.30, lw=0, zorder=1)
    ax1.plot(trel, act[False], color=C_NORM, lw=1.8, zorder=2, label="Active normal")
    ax1.plot(trel, act[True], color=C_ELE, lw=2.2, zorder=3, label="Active elephant")
    ax1.set_ylabel("Active requests")
    ymax = 1050 if kind == "burst" else max(act[False].max(), act[True].max()) * 1.6
    ax1.set_ylim(0, ymax)
    ax2 = ax1.twinx(); ax2.plot(trel, kv, color=C_KV, lw=2.2, zorder=4, label="KV cache usage")
    ax2.set_ylabel("KV cache usage (%)", color=C_KV); ax2.tick_params(axis="y", labelcolor=C_KV); ax2.set_ylim(0, 105)
    clear = fin[False].max()
    ax1.axvline(clear, color="#2F4A6D", ls="--", lw=1.8, zorder=2)
    if kind == "burst":
        ax1.text(clear * 1.25, ymax * 0.53, "last normal\nrequest completes", color="#2F4A6D", fontsize=12, fontweight="bold")
    else:
        ax1.text(clear * 0.85, ymax * 0.80, "last normal\nrequest completes", color="#2F4A6D", fontsize=12, fontweight="bold", ha="right")
    ax1.set_xlabel("Elapsed time (s)")
    ax1.text(0.012, 1.03, tag, transform=ax1.transAxes, fontsize=14, fontweight="bold", va="bottom", ha="left")
    ax1.grid(True, which="both", alpha=0.18, ls="--", zorder=0)
    for a in (ax1, ax2):
        for l in a.get_xticklabels() + a.get_yticklabels(): l.set_fontweight("bold")
    print(kind, "normals", len(fin[False]), "elephants", len(fin[True]), "last normal", round(clear, 1),
          "peak KV %.1f%% at %.0fs" % (kv.max(), trel[kv.argmax()]), "max active normal", act[False].max(), "max active ele", act[True].max())
    if kind == "burst":
        h1, l1 = ax1.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
        ax1.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=10.5, framealpha=0.95, edgecolor="#CCCCCC",
                   handlelength=1.6, borderpad=0.4, labelspacing=0.3, bbox_to_anchor=(0.055, 0.98))
Path(_a.out).parent.mkdir(parents=True, exist_ok=True)
fig.tight_layout(); fig.savefig(_a.out, bbox_inches="tight"); print("saved", _a.out)
