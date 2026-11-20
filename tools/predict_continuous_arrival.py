#!/usr/bin/env python
"""Offline prediction of continuous-arrival cells from the batched cost model.

Calibrate the batched form on an equal-length grid (B concurrent requests of L output
tokens each), then predict every request of one or more continuous-arrival cells with
the discrete-event simulation in tools/continuous_sim.py. No parameter is fitted on the
cells being predicted.

    grid:  T(B, L) = c_step*L + c_seq*B*L + d*B*L^2   (weighted LSQ on relative error, no intercept)
    step:  t = c_step + c_seq*B_t + 2*d*sum_i ctx_i + c_pf*prefill_tokens
    c_pf, h0 from a single-request prefill probe (TTFT = h0 + c_step + c_seq + c_pf*P).
    Comparator "no_kv_term": the same pipeline with d fixed to 0 and c_step, c_seq refitted.

Engine limits (KV capacity in tokens, max_num_seqs, max_num_batched_tokens) are given on
the command line or parsed from a vLLM server log.

Usage:
    python tools/predict_continuous_arrival.py --grid grid.json --prefill-probe probe.json \
        --cell poisson=cell_poisson_requests.ndjson --cell bursty=cell_bursty_requests.ndjson \
        --kv-cap 3000000 --out prediction.json
"""
import argparse
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from continuous_sim import simulate  # noqa: E402


def fit_grid(cells, with_d=True):
    rows, y = [], []
    for c in cells:
        if not c.get("exact"):
            continue
        B, L, T = c["batch"], c["L_out"], c["wall_s"]
        feats = [L, B * L] + ([B * L * L] if with_d else [])
        rows.append([f / T for f in feats]); y.append(1.0)
    coef, *_ = np.linalg.lstsq(np.array(rows), np.array(y), rcond=None)
    c_step, c_seq = coef[0], coef[1]; d = coef[2] if with_d else 0.0
    errs = []
    for c in cells:
        B, L, T = c["batch"], c["L_out"], c["wall_s"]
        errs.append((c_step * L + c_seq * B * L + d * B * L * L) / T - 1)
    return dict(c_step=float(c_step), c_seq=float(c_seq), d=float(d),
                grid_mean_abs_err=float(np.mean(np.abs(errs))), grid_max_abs_err=float(np.max(np.abs(errs))))


def fit_prefill(probe, c_step, c_seq):
    P = np.array([p["prompt_tokens"] for p in probe], float); T = np.array([p["ttft_s"] for p in probe], float)
    A = np.vstack([np.ones_like(P), P]).T
    (a, b), *_ = np.linalg.lstsq(A, T, rcond=None)
    return dict(c_pf=float(b), h0=float(max(0.0, a - c_step - c_seq)))


def pct(x, q):
    return float(np.percentile(np.array(x, float), q))


def evaluate(path, p, pf, kv, mns, chunk):
    recs = [json.loads(l) for l in open(path) if l.strip()]
    bad = [r for r in recs if r["error"] or r["completion_tokens"] != r["L_target"]]
    recs = [r for r in recs if not (r["error"] or r["completion_tokens"] != r["L_target"])]
    recs.sort(key=lambda r: r["t_send"])
    reqs = [dict(arrival=r["t_send"], prompt=r["prompt_tokens"], out=r["completion_tokens"]) for r in recs]
    sim = simulate(reqs, p["c_step"], p["c_seq"], p["d"], pf["c_pf"], pf["h0"], kv, max_num_seqs=mns, chunk=chunk)
    out = dict(n=len(recs), dropped=len(bad), sim_preemptions=sim["preemptions"], sim_running_peak=sim["running_peak"],
               sim_kv_peak_frac=round(sim["kv_peak_frac"], 3))
    meas_wall = max(r["t_finish"] for r in recs); out["wall_meas_s"] = round(meas_wall, 1)
    out["wall_pred_s"] = round(sim["last_finish"] + pf["h0"], 1); out["wall_err"] = round(out["wall_pred_s"] / meas_wall - 1, 4)
    for cls in ["normal", "elephant"]:
        idx = [i for i, r in enumerate(recs) if r["cls"] == cls]
        me = [recs[i]["t_finish"] - recs[i]["t_send"] for i in idx]; pe = [sim["e2e"][i] for i in idx]
        mt = [recs[i]["t_first"] - recs[i]["t_send"] for i in idx if recs[i]["t_first"] is not None]
        pt = [sim["ttft"][i] for i in idx if recs[i]["t_first"] is not None]
        rel = [p_ / m - 1 for p_, m in zip(pe, me)]
        o = dict(n=len(idx), e2e_p50_meas=round(pct(me, 50), 2), e2e_p50_pred=round(pct(pe, 50), 2),
                 e2e_p99_meas=round(pct(me, 99), 2), e2e_p99_pred=round(pct(pe, 99), 2),
                 per_request_abs_err_median=round(float(np.median(np.abs(rel))), 4),
                 per_request_abs_err_p90=round(pct(np.abs(rel), 90), 4),
                 ttft_p50_meas=round(pct(mt, 50), 3), ttft_p50_pred=round(pct(pt, 50), 3),
                 ttft_p99_meas=round(pct(mt, 99), 3), ttft_p99_pred=round(pct(pt, 99), 3))
        if cls == "normal":
            o["slo_meas"] = round(float(np.mean([(t <= 2) and (e <= 60) for t, e in zip(mt, me)])), 4)
            o["slo_pred"] = round(float(np.mean([(t <= 2) and (e <= 60) for t, e in zip(pt, pe)])), 4)
        else:
            o["each"] = [dict(L=recs[i]["completion_tokens"], meas_s=round(m, 1), pred_s=round(p_, 1), err=round(p_ / m - 1, 4))
                         for i, m, p_ in zip(idx, me, pe)]
        out[cls] = o
    return out


def engine_limits(server_log):
    log = open(server_log, errors="ignore").read()
    kv = int(re.search(r"GPU KV cache size: ([\d,]+) tokens", log).group(1).replace(",", ""))
    mns = re.search(r"max_num_seqs=(\d+)", log); mbt = re.search(r"max_num_batched_tokens=(\d+)", log)
    return kv, int(mns.group(1)) if mns else None, int(mbt.group(1)) if mbt else None


def main():
    ap = argparse.ArgumentParser(description="Predict continuous-arrival cells from the batched cost model.")
    ap.add_argument("--grid", required=True, help="equal-length grid JSON (list of {batch, L_out, wall_s, exact})")
    ap.add_argument("--prefill-probe", required=True, help="JSON list of {prompt_tokens, ttft_s}")
    ap.add_argument("--cell", action="append", default=[], metavar="NAME=NDJSON", help="cell to predict (repeatable)")
    ap.add_argument("--server-log", default=None, help="vLLM server log to read engine limits from")
    ap.add_argument("--kv-cap", type=int, default=None)
    ap.add_argument("--max-num-seqs", type=int, default=None)
    ap.add_argument("--chunk", type=int, default=None, help="max_num_batched_tokens")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    kv, mns, chunk = a.kv_cap, a.max_num_seqs, a.chunk
    if a.server_log:
        lkv, lmns, lchunk = engine_limits(a.server_log)
        kv = kv or lkv; mns = mns or lmns; chunk = chunk or lchunk
    if kv is None:
        ap.error("--kv-cap (or --server-log) is required")
    mns = mns or 256; chunk = chunk or 8192

    grid = json.load(open(a.grid))
    probe = json.load(open(a.prefill_probe))
    res = dict(engine=dict(kv_cap=kv, max_num_seqs=mns, chunk=chunk))
    for name, with_d in [("ours", True), ("no_kv_term", False)]:
        p = fit_grid(grid, with_d); pf = fit_prefill(probe, p["c_step"], p["c_seq"])
        res[name] = dict(params={**p, **pf})
        for c in a.cell:
            cname, path = c.split("=", 1)
            res[name][cname] = evaluate(path, p, pf, kv, mns, chunk)
    print(json.dumps(res, indent=1))
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
