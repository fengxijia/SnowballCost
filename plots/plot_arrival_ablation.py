# -*- coding: utf-8 -*-
"""Appendix figure "Continuous arrival with resident elephants" (steady_throughput.pdf):
normal requests completed per minute (bars) and the number of resident elephants (line)
in one Poisson-arrival cell written by src/client_loadgen.py.

Usage:
    python plots/plot_arrival_ablation.py --cell <dir with requests_*.ndjson> --out figs/steady_throughput.pdf
"""
import argparse, glob, json, os


def pct(xs, p):
    xs = sorted(xs)
    if not xs:
        return float("nan")
    k = (len(xs) - 1) * p / 100.0
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def load(d):
    rows = []
    for f in glob.glob(os.path.join(d, "requests_*.ndjson")):
        for line in open(f, encoding="utf-8"):
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except Exception:
                    pass
    return rows


def cell_stats(rows):
    norm = [r for r in rows if not r.get("is_elephant")]
    ele = [r for r in rows if r.get("is_elephant")]
    ne = [r["e2e_c"] for r in norm if r.get("e2e_c") == r.get("e2e_c")]
    nt = [r["ttft_c"] for r in norm if r.get("ttft_c") == r.get("ttft_c")]
    ee = [r["e2e_c"] for r in ele if r.get("e2e_c") == r.get("e2e_c")]
    return dict(n=len(rows), ne=len(norm), ee=len(ele),
                n_e2e50=pct(ne, 50), n_e2e99=pct(ne, 99),
                n_ttft99=pct(nt, 99), e_e2e50=pct(ee, 50))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", required=True, help="directory holding the cell's requests_*.ndjson")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    print("cell stats:", cell_stats(load(args.cell)))

    d = load(args.cell)
    norm = [r for r in d if not r.get("is_elephant")]
    ele = [r for r in d if r.get("is_elephant")]
    comp = [(r.get("arrival_time", 0) or 0) + r["e2e_c"] for r in norm if r.get("e2e_c") == r.get("e2e_c")]
    ewin = [((r.get("arrival_time", 0) or 0), (r.get("arrival_time", 0) or 0) + r["e2e_c"])
            for r in ele if r.get("e2e_c") == r.get("e2e_c")]
    if comp:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        W = 60.0
        tmax = max(comp)
        nb = int(tmax // W) + 1
        xs = [(b + 0.5) * W for b in range(nb)]
        tput = [sum(1 for c in comp if b * W <= c < (b + 1) * W) * (60.0 / W) for b in range(nb)]
        eleph = [sum(1 for a, bb in ewin if a <= (b + 0.5) * W <= bb) for b in range(nb)]
        fig, ax1 = plt.subplots(figsize=(5.4, 2.6))
        ax1.bar(xs, tput, width=W * 0.9, color="#4C78A8", alpha=0.85, label="normal completed/min")
        ax1.set_xlabel("time (s)"); ax1.set_ylabel("normal req completed / min", color="#4C78A8")
        ax1.tick_params(axis="y", labelcolor="#4C78A8")
        ax2 = ax1.twinx()
        ax2.plot(xs, eleph, color="#E45756", marker="o", ms=3, lw=1.6, label="resident elephants")
        ax2.set_ylabel("# resident elephants", color="#E45756")
        ax2.tick_params(axis="y", labelcolor="#E45756")
        ax2.set_ylim(0, max(eleph) + 1)
        fig.tight_layout()
        out = args.out
        fig.savefig(out, bbox_inches="tight"); print("wrote", out)


if __name__ == "__main__":
    main()
