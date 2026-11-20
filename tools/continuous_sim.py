#!/usr/bin/env python
"""Discrete-event simulation of continuous batching driven by the per-step cost model.

Per-step model:
    t_step = c_step + c_seq * B_t + 2 d * sum_i l_i(t) + c_pf * (prefill tokens in this step)
where B_t is the number of running sequences and l_i(t) the context of sequence i. The
simulation replays a measured arrival sequence (arrival time, prompt length, output
length) through FCFS admission with a max_num_seqs limit, a KV-cache capacity in tokens,
chunked prefill with a per-step token budget, and recompute preemption, and returns
per-request TTFT / E2E and the cell wall clock.

Parameters (none fitted on the cell being predicted):
    d             : from a single-stream fit of the same deployment (tools/fit_cost_model.py),
                    passed with --d;
    c_pf          : slope of TTFT vs prompt length on the calibration cell (no elephants);
    c_step, c_seq : weighted regression of per-request mean step time on the reconstructed
                    batch size in the calibration cell, with the KV and prefill terms fixed;
    h0            : client-side constant so that the simulated TTFT median matches the
                    calibration cell.
A comparator with the KV term removed (d = 0, c_step and c_seq refitted) is always run.

Each cell directory holds one requests_*.ndjson written by src/client_loadgen.py and,
optionally, the matching kv_*.csv server-metrics series.

Usage:
    python tools/continuous_sim.py --calib-cell data/<...>/p0 \
        --cell p0.01=data/<...>/p0.01 --d 2.72e-8 --kv-cap 1266720 --out sim.json
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
from collections import deque

import numpy as np

MAX_NUM_SEQS = 1024
CHUNK_TOKENS = 8192


# ----------------------------------------------------------------------------- data
def load_cell(cell_dir):
    f = sorted(glob.glob(os.path.join(cell_dir, "requests_*.ndjson")))
    assert len(f) == 1, f"expected one requests_*.ndjson in {cell_dir}, found {f}"
    rows = [json.loads(l) for l in open(f[0]) if l.strip()]
    reqs = []
    for r in rows:
        if not r.get("output_len_tokens") or r.get("ttft_s") is None:
            continue
        reqs.append(dict(
            id=r["request_id"], arrival=float(r["arrival_time"]), prompt=int(r["prompt_len_tokens"]),
            out=int(r["output_len_tokens"]), ttft=float(r["ttft_s"]), e2e=float(r["e2e_c"]),
            decode=float(r["decode_c"]), ele=bool(r["is_elephant"]),
            target=int(r.get("target_output_tokens") or r["output_len_tokens"])))
    reqs.sort(key=lambda x: x["arrival"])
    return reqs


def load_kv_probe(cell_dir):
    f = sorted(glob.glob(os.path.join(cell_dir, "kv_*.csv")))
    if not f:
        return None
    t, use, run = [], [], []
    for r in csv.DictReader(open(f[0])):
        try:
            t.append(float(r["t"])); use.append(float(r["kv_cache_usage"])); run.append(float(r["num_requests_running"]))
        except (ValueError, KeyError):
            continue
    return np.array(t), np.array(use), np.array(run)


# ----------------------------------------------------------------------------- fits
def fit_prefill(reqs):
    """TTFT = a + c_pf * prompt on a no-elephant cell."""
    P = np.array([r["prompt"] for r in reqs], float); tt = np.array([r["ttft"] for r in reqs])
    (a, c_pf), *_ = np.linalg.lstsq(np.stack([np.ones_like(P), P], 1), tt, rcond=None)
    res = tt - (a + c_pf * P)
    return dict(intercept=float(a), c_pf=float(c_pf), n=len(P), resid_p50=float(np.median(np.abs(res))))


def reconstruct_features(reqs):
    """Time-averaged batch size, KV sum and prefill load each request saw while decoding, from measured
    timelines (decode interval of j = [a_j + ttft_j, a_j + e2e_j], context grows linearly in it)."""
    a = np.array([r["arrival"] for r in reqs]); s = a + np.array([r["ttft"] for r in reqs]); e = a + np.array([r["e2e"] for r in reqs])
    P = np.array([r["prompt"] for r in reqs], float); L = np.array([r["out"] for r in reqs], float)
    dur = np.maximum(e - s, 1e-9)
    n = len(reqs)
    Bbar = np.zeros(n); KVbar = np.zeros(n); PF = np.zeros(n)
    for i in range(n):
        lo = np.maximum(s, s[i]); hi = np.minimum(e, e[i]); ov = np.clip(hi - lo, 0, None)
        m = ov > 0
        Bbar[i] = ov[m].sum() / dur[i]
        # mean progress fraction of j over the overlap: ((lo+hi)/2 - s_j)/dur_j
        frac = ((lo[m] + hi[m]) / 2 - s[m]) / dur[m]
        KVbar[i] = (ov[m] * (P[m] + L[m] * frac)).sum() / dur[i]
        PF[i] = P[(a >= s[i]) & (a < e[i])].sum()
    return Bbar, KVbar, PF


def fit_step_params(reqs, d, c_pf, subset=None):
    """Weighted LS of per-request mean step time on batch size, KV term and prefill term fixed."""
    if subset is not None:
        reqs = [r for r in reqs if subset(r)]
    Bbar, KVbar, PF = reconstruct_features(reqs)
    L = np.array([r["out"] for r in reqs], float); dec = np.array([r["decode"] for r in reqs])
    m = L >= 8
    steps = L[m] - 1
    s = dec[m] / steps
    y = s - 2 * d * KVbar[m] - c_pf * PF[m] / steps
    X = np.stack([np.ones(m.sum()), Bbar[m]], 1)
    w = np.sqrt(steps)
    (c_step, c_seq), *_ = np.linalg.lstsq(X * w[:, None], y * w, rcond=None)
    pred = X @ np.array([c_step, c_seq])
    return dict(c_step=float(c_step), c_seq=float(c_seq), n=int(m.sum()), B_range=[float(Bbar[m].min()), float(Bbar[m].max())],
                B_mean=float(Bbar[m].mean()), resid_rel_p50=float(np.median(np.abs(y - pred) / y)))


# ----------------------------------------------------------------------------- simulation
def simulate(reqs, c_step, c_seq, d, c_pf, h0, kv_cap, max_num_seqs=MAX_NUM_SEQS, chunk=CHUNK_TOKENS):
    """Discrete-event continuous batching. Returns per-request (ttft, e2e), wall, peaks, timeline."""
    n = len(reqs)
    arr = [r["arrival"] for r in reqs]; P = [r["prompt"] for r in reqs]; OUT = [r["out"] for r in reqs]
    ttft = [None] * n; fin = [None] * n
    ptr = 0
    waiting = deque()          # request idx, FCFS (preempted ones go to the front)
    running = []               # list of [idx, ctx_in_kv, prefill_left, out_left]
    kv_used = 0
    t = 0.0
    n_steps = 0; waiting_peak = 0; running_peak = 0; kv_peak = 0; preemptions = 0
    timeline = []              # (t, B, kv_used) sampled every 200 steps
    while ptr < n or waiting or running:
        while ptr < n and arr[ptr] <= t:
            waiting.append(ptr); ptr += 1
        if not running and not waiting:
            t = arr[ptr]; continue
        # preempt if resident KV overflowed (recompute mode: last admitted goes back to the queue)
        while kv_used > kv_cap and running:
            idx, ctx, pl, ol = running.pop()
            kv_used -= ctx; preemptions += 1
            # its already generated tokens become part of the re-prefill
            gen = OUT[idx] - ol
            waiting.appendleft(idx); reqs[idx]["_replay"] = (P[idx] + gen, ol)
        # admit FCFS while capacity allows
        while waiting and len(running) < max_num_seqs:
            idx = waiting[0]
            need, out_left = reqs[idx].get("_replay", (P[idx], OUT[idx]))
            if kv_used + need > kv_cap:
                break
            waiting.popleft()
            running.append([idx, 0, need, out_left])
        waiting_peak = max(waiting_peak, len(waiting)); running_peak = max(running_peak, len(running))
        # build the step: decode tokens first, then prefill chunks up to the token budget
        B = len(running)
        budget = chunk - sum(1 for r in running if r[2] == 0)
        pf_tokens = 0
        pf_plan = []
        for r in running:
            if r[2] > 0 and budget > 0:
                k = min(r[2], budget); budget -= k; pf_tokens += k; pf_plan.append((r, k))
        step = c_step + c_seq * B + 2 * d * kv_used + c_pf * pf_tokens
        t += step; n_steps += 1
        finished = []
        for r in running:
            idx, ctx, pl, ol = r
            if pl > 0:
                k = next((k for rr, k in pf_plan if rr is r), 0)
                r[1] += k; r[2] -= k; kv_used += k
                if r[2] == 0:                       # prefill done: first token sampled at this step
                    if ttft[idx] is None:
                        ttft[idx] = t - arr[idx] + h0
                    r[3] -= 1
                    if r[3] == 0:
                        fin[idx] = t; finished.append(r)
            else:
                r[1] += 1; r[3] -= 1; kv_used += 1
                if r[3] == 0:
                    fin[idx] = t; finished.append(r)
        for r in finished:
            kv_used -= r[1]; running.remove(r)
        kv_peak = max(kv_peak, kv_used)
        if n_steps % 200 == 0:
            timeline.append((t, B, kv_used))
    e2e = [fin[i] - arr[i] + h0 for i in range(n)]
    for r in reqs:
        r.pop("_replay", None)
    return dict(ttft=ttft, e2e=e2e, last_finish=max(fin), n_steps=n_steps, waiting_peak=waiting_peak,
                running_peak=running_peak, kv_peak_tokens=kv_peak, kv_peak_frac=kv_peak / kv_cap,
                preemptions=preemptions, timeline=timeline)


# ----------------------------------------------------------------------------- comparison
def pct(x, q):
    return float(np.percentile(np.asarray(x, float), q))


def compare(reqs, sim):
    a = np.array([r["arrival"] for r in reqs])
    nor = [i for i, r in enumerate(reqs) if not r["ele"]]; ele = [i for i, r in enumerate(reqs) if r["ele"]]
    m_e2e = np.array([r["e2e"] for r in reqs]); s_e2e = np.array(sim["e2e"])
    m_tt = np.array([r["ttft"] for r in reqs]); s_tt = np.array(sim["ttft"])
    last_meas = float((a + m_e2e).max()); last_sim = float(sim["last_finish"] + 0)  # sim last_finish excludes h0
    out = dict(
        wall=dict(measured_last_completion_s=last_meas, predicted_last_completion_s=last_sim,
                  err=(last_sim - last_meas) / last_meas),
        normal=dict(n=len(nor),
                    e2e_p50=dict(measured=pct(m_e2e[nor], 50), predicted=pct(s_e2e[nor], 50)),
                    e2e_p99=dict(measured=pct(m_e2e[nor], 99), predicted=pct(s_e2e[nor], 99)),
                    e2e_max=dict(measured=float(m_e2e[nor].max()), predicted=float(s_e2e[nor].max())),
                    ttft_p50=dict(measured=pct(m_tt[nor], 50), predicted=pct(s_tt[nor], 50)),
                    ttft_p99=dict(measured=pct(m_tt[nor], 99), predicted=pct(s_tt[nor], 99)),
                    ttft_max=dict(measured=float(m_tt[nor].max()), predicted=float(s_tt[nor].max())),
                    per_request_e2e_abs_rel_err_p50=float(np.median(np.abs(s_e2e[nor] - m_e2e[nor]) / m_e2e[nor])),
                    per_request_e2e_abs_rel_err_p90=pct(np.abs(s_e2e[nor] - m_e2e[nor]) / m_e2e[nor], 90),
                    per_request_e2e_signed_rel_err_mean=float(np.mean((s_e2e[nor] - m_e2e[nor]) / m_e2e[nor])),
                    e2e_slo60_pass=dict(measured=float((m_e2e[nor] <= 60).mean()), predicted=float((s_e2e[nor] <= 60).mean())),
                    ttft_slo2_pass=dict(measured=float((m_tt[nor] <= 2).mean()), predicted=float((s_tt[nor] <= 2).mean()))),
        elephants=[dict(arrival=reqs[i]["arrival"], prompt=reqs[i]["prompt"], out=reqs[i]["out"],
                        e2e_measured=reqs[i]["e2e"], e2e_predicted=float(s_e2e[i]),
                        err=float((s_e2e[i] - reqs[i]["e2e"]) / reqs[i]["e2e"]),
                        ttft_measured=reqs[i]["ttft"], ttft_predicted=float(s_tt[i])) for i in ele],
        sim=dict(n_steps=sim["n_steps"], waiting_peak=sim["waiting_peak"], running_peak=sim["running_peak"],
                 kv_peak_tokens=sim["kv_peak_tokens"], kv_peak_frac=sim["kv_peak_frac"], preemptions=sim["preemptions"]),
    )
    if ele:
        errs = np.array([e["err"] for e in out["elephants"]])
        out["elephant_summary"] = dict(n=len(ele), mean_abs_err=float(np.abs(errs).mean()), mean_signed_err=float(errs.mean()),
                                       max_abs_err=float(np.abs(errs).max()))
    # TTFT distribution (normals): histogram on shared bins
    bins = [0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 1, 2, 5, 100]
    hm, _ = np.histogram(m_tt[nor], bins); hs, _ = np.histogram(s_tt[nor], bins)
    out["normal_ttft_hist"] = dict(bins_s=bins, measured=hm.tolist(), predicted=hs.tolist())
    # normal E2E by arrival window (60 s bins) so the drift under elephants is visible
    win = []
    for lo in range(0, int(a.max()) + 60, 60):
        idx = [i for i in nor if lo <= a[i] < lo + 60]
        if idx:
            win.append(dict(t_bin_s=lo, n=len(idx), e2e_p50_measured=pct(m_e2e[idx], 50), e2e_p50_predicted=pct(s_e2e[idx], 50),
                            e2e_p99_measured=pct(m_e2e[idx], 99), e2e_p99_predicted=pct(s_e2e[idx], 99)))
    out["normal_e2e_by_arrival_window"] = win
    # E2E of the 512-token normals only (same output length -> cleaner view of the step-time drift)
    full = [i for i in nor if reqs[i]["out"] >= 512]
    if full:
        out["normal_512tok"] = dict(n=len(full), e2e_p50=dict(measured=pct(m_e2e[full], 50), predicted=pct(s_e2e[full], 50)),
                                    e2e_p99=dict(measured=pct(m_e2e[full], 99), predicted=pct(s_e2e[full], 99)))
    return out
def kv_capacity_check(cell_dir, sim, kv_cap):
    """Probe peak usage fraction vs the simulated peak of resident tokens.
    implied capacity = simulated peak tokens / probe peak fraction."""
    probe = load_kv_probe(cell_dir)
    if probe is None:
        return None
    t, use, run = probe
    return dict(assumed_capacity_tokens=kv_cap, probe_usage_max=float(use.max()), probe_running_max=int(run.max()),
                sim_kv_peak_tokens=sim["kv_peak_tokens"], sim_kv_peak_frac=sim["kv_peak_frac"], sim_running_peak=sim["running_peak"],
                implied_capacity_tokens=float(sim["kv_peak_tokens"] / use.max()) if use.max() > 0 else None)


def drain_phase_step_diagnostic(cell_dir, reqs, kv_cap, c_step, c_seq, d):
    """Measured step time vs resident KV tokens in the pure-elephant drain phase, from the KV probe:
    tokens/s = d(usage*capacity)/dt over 90 s windows, step = n / (tokens/s) while all n elephants run.
    Compared with the model step c_step + n c_seq + 2 d sum_l. Diagnostic only (uses the predicted cell)."""
    probe = load_kv_probe(cell_dir)
    if probe is None:
        return None
    t, u, r = probe
    k = np.argmax(r > 0); s0 = min(x["arrival"] + x["ttft"] for x in reqs); t = t - (t[k] - s0)
    last_normal_end = max(x["arrival"] + x["e2e"] for x in reqs if not x["ele"])
    first_ele_end = min(x["arrival"] + x["e2e"] for x in reqs if x["ele"])
    n_ele = sum(1 for x in reqs if x["ele"])
    W = 90.0; rows = []
    for a in np.arange(last_normal_end + 30, first_ele_end - 100, W):
        m = (t >= a) & (t < a + W) & (r == n_ele)
        if m.sum() < 20:
            continue
        tok = u[m] * kv_cap; slope = np.polyfit(t[m], tok, 1)[0]
        if slope <= 0:
            continue
        step = n_ele / slope; model = c_step + n_ele * c_seq + 2 * d * tok.mean()
        rows.append(dict(t_mid_s=float(a + W / 2), sum_l_tokens=float(tok.mean()), step_measured_s=float(step),
                         step_model_s=float(model), ratio=float(step / model)))
    if not rows:
        return None
    X = np.array([x["sum_l_tokens"] for x in rows]); Y = np.array([x["step_measured_s"] for x in rows])
    piece = []
    for lo, hi in [(0, 3.5e5), (3.5e5, 7e5), (7e5, 1.2e6)]:
        m = (X >= lo) & (X < hi)
        if m.sum() >= 3:
            (a0, sl), *_ = np.linalg.lstsq(np.stack([np.ones(m.sum()), X[m]], 1), Y[m], rcond=None)
            piece.append(dict(sum_l_range=[lo, hi], n_windows=int(m.sum()), intercept_s=float(a0), d_eff=float(sl / 2)))
    return dict(window_s=W, n_resident=n_ele, model_intercept_s=c_step + n_ele * c_seq, model_d=d,
                windows=rows[::2], piecewise_fits=piece)


def normal_512_by_window(reqs, sim, width=180):
    """E2E of the 512-token normals by arrival window: measured vs predicted."""
    a = np.array([r["arrival"] for r in reqs]); m_e2e = np.array([r["e2e"] for r in reqs]); s_e2e = np.array(sim["e2e"])
    out = []
    for lo in range(0, int(a.max()) + width, width):
        idx = [i for i, r in enumerate(reqs) if (not r["ele"]) and r["out"] >= 512 and lo <= a[i] < lo + width]
        if idx:
            out.append(dict(t_bin_s=lo, n=len(idx), e2e_p50_measured=pct(m_e2e[idx], 50), e2e_p50_predicted=pct(s_e2e[idx], 50),
                            e2e_p99_measured=pct(m_e2e[idx], 99), e2e_p99_predicted=pct(s_e2e[idx], 99)))
    return out


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="Predict mixed-workload cells with the per-step cost model.")
    ap.add_argument("--calib-cell", required=True, help="cell directory without elephants (calibration)")
    ap.add_argument("--cell", action="append", default=[], metavar="NAME=DIR",
                    help="cell to predict (repeatable)")
    ap.add_argument("--d", type=float, required=True, help="KV coefficient d [s/tok^2] from a single-stream fit")
    ap.add_argument("--kv-cap", type=int, required=True, help="engine KV-cache capacity in tokens")
    ap.add_argument("--max-num-seqs", type=int, default=MAX_NUM_SEQS)
    ap.add_argument("--chunk", type=int, default=CHUNK_TOKENS, help="max_num_batched_tokens")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    p0 = load_cell(args.calib_cell)
    pf = fit_prefill(p0)
    c_pf = pf["c_pf"]
    out = dict(_meta=dict(
        model="t_step = c_step + c_seq*B_t + 2d*sum_i l_i(t) + c_pf*prefill_tokens_in_step; continuous batching, FCFS, "
              f"max_num_seqs={args.max_num_seqs}, max_num_batched_tokens={args.chunk}, recompute preemption",
        kv_capacity_tokens=args.kv_cap, d=args.d), prefill_fit=pf, params={}, cells={})

    fits = {}
    for vname, d in dict(primary=args.d, no_kv_term=0.0).items():
        f = fit_step_params(p0, d, c_pf)
        sim0 = simulate(p0, f["c_step"], f["c_seq"], d, c_pf, 0.0, args.kv_cap, args.max_num_seqs, args.chunk)
        h0 = float(np.median(np.array([r["ttft"] for r in p0]) - np.array(sim0["ttft"])))
        fits[vname] = dict(d=d, c_pf=c_pf, h0=h0, **f)
    out["params"] = fits

    cells = [("calibration", args.calib_cell, p0)] + [
        (c.split("=", 1)[0], c.split("=", 1)[1], load_cell(c.split("=", 1)[1])) for c in args.cell]
    for name, cdir, reqs in cells:
        res = dict(role="calibration (in-sample check)" if name == "calibration" else "prediction", variants={})
        sim_primary = None
        for vname, p in fits.items():
            sim = simulate(reqs, p["c_step"], p["c_seq"], p["d"], c_pf, p["h0"], args.kv_cap, args.max_num_seqs, args.chunk)
            res["variants"][vname] = compare(reqs, sim)
            if vname == "primary":
                sim_primary = sim
        res["kv_capacity_check"] = kv_capacity_check(cdir, sim_primary, args.kv_cap)
        if any(r["ele"] for r in reqs):
            res["drain_phase_diagnostic"] = drain_phase_step_diagnostic(
                cdir, reqs, args.kv_cap, fits["primary"]["c_step"], fits["primary"]["c_seq"], fits["primary"]["d"])
        res["normal_512_by_window"] = normal_512_by_window(reqs, sim_primary)
        out["cells"][name] = res

        print(f"\n== {name}: {res['role']}")
        for v, r in res["variants"].items():
            w = r["wall"]; nn = r["normal"]
            line = (f"  [{v:>10}] wall {w['measured_last_completion_s']:.0f} -> {w['predicted_last_completion_s']:.0f} s ({w['err']:+.1%}); "
                    f"normal E2E p50 {nn['e2e_p50']['measured']:.2f}->{nn['e2e_p50']['predicted']:.2f}, "
                    f"p99 {nn['e2e_p99']['measured']:.2f}->{nn['e2e_p99']['predicted']:.2f}")
            if "elephant_summary" in r:
                es = r["elephant_summary"]
                line += f"; elephants mean|err| {es['mean_abs_err']:.1%}"
            print(line)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=1)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
