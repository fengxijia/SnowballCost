#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Figure 5: median elephant inference time (TTFT + decode) against output length in the burst
mixed workload (Qwen2.5-72B, vLLM), one curve per elephant fraction p_ele, and the slowdown
ratios of Section 5.4 relative to the p_ele=0.001 cell.

Each --mixed-dir holds requests_*.ndjson files whose names carry _p<p_ele>_l<eta>_
(and optionally the matching kv_*.csv and a server.log). The first directory that
provides a (p_ele, eta) cell wins.

Usage:
    python plots/plot_mixed_vs_single.py --mixed-dir D1 --mixed-dir D2 ... \
        --out figs/fig_mixed_vs_single.pdf \
        [--summary-out mixed_vs_single.json]
"""
import argparse, json, csv, glob, re, statistics
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_ap = argparse.ArgumentParser(description="mixed vs single figure")
_ap.add_argument("--mixed-dir", action="append", required=True)
_ap.add_argument("--kv-capacity", type=int, default=None,
                 help="KV-cache capacity in tokens, used when no server.log is present")
_ap.add_argument("--out", required=True)
_ap.add_argument("--summary-out", default=None)
_a = _ap.parse_args()

plt.rcParams.update({"font.family":"serif","font.serif":["Liberation Serif","DejaVu Serif"],
    "font.weight":"bold","axes.labelweight":"bold","font.size":14,"axes.labelsize":15.5,
    "xtick.labelsize":13,"ytick.labelsize":13,"lines.linewidth":2.0,"lines.markersize":7.5,
    "axes.linewidth":1.1,"savefig.dpi":300})
def kfmt(v,_): return f"{v/1000:.0f}K" if v>=1000 else f"{v:.0f}"
BLUE = "#3A7CA5"
# per-p_ele curve style: color, marker
PSTYLE = {0.001: ("#7B5EA7", "^"),   # purple, triangle
          0.005: ("#3E8E5A", "D"),   # green, diamond
          0.01:  ("#C1362F", "s"),   # red (canonical), square
          0.02:  ("#D98E04", "v")}   # amber, down-triangle

MIXED_SESSIONS = [Path(d) for d in _a.mixed_dir]

FNAME_RE = re.compile(r"_p([0-9.]+)_l([0-9.]+)_")

def cell_stats(path):
    lens, its = [], []
    for line in open(path):
        r = json.loads(line)
        if not r.get("is_elephant"): continue
        L = r.get("output_len_tokens") or 0
        if L <= 5000: continue                    # drop early exits
        ttft = r.get("ttft_s", r.get("ttft_c", 0)) or 0
        dec = r.get("decode_s") or r.get("decode_c")
        if not dec: continue
        lens.append(L); its.append(ttft + dec)
    return lens, its


def kv_context(ndjson_path, lens):
    """How much of the KV cache this cell's elephants actually ask for.

    Recorded so nobody explains a curve crossing 1.0 by "the elephants stopped
    fitting" without checking: p=0.005 crosses at eta~0.5 while sitting at only
    ~31% occupancy, so that crossing is a batch-sharing effect, not a capacity
    wall. Both an analytic share (sum of elephant output / cache size) and the
    probe's measured peak are kept, because they agree closely and either alone
    is easy to wave away.
    """
    src = Path(ndjson_path).resolve()
    cell = src.parent
    cap = _a.kv_capacity
    for cand in (cell / "server.log", cell.parent / "server.log",
                 cell.parent.parent / "server.log"):
        if cand.exists():
            m = re.search(r"GPU KV cache size: ([\d,]+) tokens",
                          cand.read_text(errors="ignore"))
            if m:
                cap = int(m.group(1).replace(",", ""))
                break
    # Pair the KV probe with its cell by run tag, never by glob: one directory holds
    # every cell of a session.
    kv_file = cell / ("kv_" + src.name[len("requests_"):-len(".ndjson")] + ".csv")
    peak = float("nan")
    if kv_file.exists():
        vals = []
        for row in csv.DictReader(open(kv_file)):
            try:
                v = float(row["kv_cache_usage"])
                if v == v:
                    vals.append(v)
            except (KeyError, TypeError, ValueError):
                pass
        if vals:
            peak = max(vals)
    total = sum(lens)
    return dict(kv_capacity_tokens=cap,
                ele_tokens_total=total,
                ele_kv_share=round(total / cap, 4) if cap else None,
                kv_peak_measured=None if peak != peak else round(peak, 4))

cells = {}   # (p, eta) -> dict
for sess in MIXED_SESSIONS:
    for f in sorted(glob.glob(str(sess/"requests_*Qwen--Qwen2.5-72B*.ndjson"))):
        m = FNAME_RE.search(Path(f).name)
        p, eta = float(m.group(1)), float(m.group(2))
        if p not in PSTYLE: continue
        # canonical elephant session is p=0.01 only; p_long session is eta=1.0 only
        lens, its = cell_stats(f)
        if not lens:
            print(f"p={p} eta={eta}: NO usable elephant data, skipped ({Path(f).name})")
            continue
        key = (p, eta)
        if key in cells:
            print(f"p={p} eta={eta}: duplicate cell, keeping first ({Path(f).name} ignored)")
            continue
        cells[key] = dict(p=p, eta=eta, n=len(lens),
                          med_len=statistics.median(lens),
                          med_it=statistics.median(its),
                          src=Path(f).name,
                          **kv_context(f, lens))
        c = cells[key]
        print(f"p={p} eta={eta}: n={c['n']} med_len={c['med_len']:.0f} mixed_it={c['med_it']:.1f}s")

# ---- reference: the p_ele=0.001 cell ----
# Its two elephants decode almost alone once the normal requests complete, so it is the reference;
# each cell's slowdown is its median inference time over the reference cell at the same eta (matched length).
REF_P = 0.001
ref = {eta: c for (p, eta), c in cells.items() if p == REF_P}
for (p, eta), c in cells.items():
    c["ref_it"] = ref[eta]["med_it"] if eta in ref else float("nan")
    c["ratio"] = c["med_it"] / c["ref_it"]

curves = {}  # p -> sorted list of cells
for (p, eta), c in cells.items():
    curves.setdefault(p, []).append(c)
for p in curves:
    curves[p].sort(key=lambda c: c["med_len"])

# ---- summary json (slowdown ratios per cell) ----
if _a.summary_out:
    json.dump(dict(inference_time="ttft_s + decode (elephants, output_len>5000)",
                   reference=f"p_ele={REF_P} cell at the same eta",
                   curves={f"p_ele={p}": [{k: c[k] for k in
                            ("eta","n","med_len","med_it","ref_it","ratio",
                             "ele_kv_share","kv_peak_measured","kv_capacity_tokens","src")}
                            for c in curves[p]] for p in sorted(curves)}),
              open(_a.summary_out, "w"), indent=2)
    print("saved:", _a.summary_out)
for p in sorted(curves):
    print(f"p={p}: " + ", ".join(f"{c['med_len']/1000:.0f}K {c['ratio']:.2f}x" for c in curves[p]))

# ---- plot ----
# Only fractions measured over the full length range are drawn (p_ele=0.02 has eta 0.6 to 1.0 only).
PLOT_P = [0.001, 0.005, 0.01]
plt.rcParams.update({"font.size":11,"axes.labelsize":11.5,"xtick.labelsize":10,"ytick.labelsize":10})
fig, ax = plt.subplots(figsize=(4.6,2.3))
for p in [q for q in sorted(curves) if q in PLOT_P]:
    col, mk = PSTYLE[p]
    mx = np.array([c["med_len"] for c in curves[p]])/1000
    my = np.array([c["med_it"] for c in curves[p]])
    pct = f"{p*100:g}%"
    ax.plot(mx, my, "-"+mk, color=col, mfc=col, mec=col,
            label=fr"$p_{{\rm ele}}$={pct}", zorder=4)
ax.set_xlabel(r"Output length $\ell$ (k tokens)")
ax.set_ylabel("Inference time (s)")
from matplotlib.ticker import MultipleLocator
ax.yaxis.set_major_locator(MultipleLocator(4000))
ax.yaxis.set_major_formatter(kfmt)
for l in ax.get_xticklabels()+ax.get_yticklabels(): l.set_fontweight("bold")
ax.legend(loc="lower center", bbox_to_anchor=(0.5,1.01), ncol=3, frameon=False,
          prop={"weight":"bold","size":10}, handlelength=1.4, columnspacing=0.8)
if 0.01 in curves:
    last = curves[0.01][-1]
    ax.annotate(f"{last['ratio']:.1f}$\\times$ the 0.1% cell",
                xy=(last["med_len"]/1000, last["med_it"]), xytext=(-128, -4),
                textcoords="offset points", fontsize=10.5, fontweight="bold",
                color=PSTYLE[0.01][0],
                bbox=dict(boxstyle="round,pad=0.25", fc="white",
                          ec=PSTYLE[0.01][0], lw=1.2))

out_pdf = Path(_a.out)
out_pdf.parent.mkdir(parents=True, exist_ok=True)
fig.tight_layout()
fig.savefig(out_pdf, bbox_inches="tight")
print("saved:", out_pdf)
