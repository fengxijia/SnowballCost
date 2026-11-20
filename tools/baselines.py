#!/usr/bin/env python
"""Held-out decode-time prediction with matched calibration (paper Tables 2 and 3).

Predictors of single-request decode time T(L):

  linear  T = cL                (least squares through the origin)
  ours    T = cL + dL^2         (two coefficients; exact from two points)
  quad3   T = a + bL + cL^2     (generic three-coefficient quadratic; needs three points)
  rf      Vidur-style random forest: feature = context length, target = per-step time
          profiled on short single requests (finite differences of decode time between
          consecutive profile lengths), total = sum of predicted step times over 1..L

Inputs are JSON lists written by tools/single_stream_client.py (fields target or
completion_tokens, decode_s, error). Errors are (predicted - measured) / measured.

Table 2 (per sweep): linear and ours calibrated on 131K and 262K, predicted at every
other length of the sweep.

Table 3 (one sweep): linear and ours on {131K, 262K}, quad3 on {131K, 262K, 524K}, and
the forest trained on a short profile (e.g. 512 to 4096 tokens); an optional extra
measured point (e.g. 65K) is added to the held-out set.

Usage:
  python tools/baselines.py \
      --sweep "vLLM 7B-1M A800x4=data/.../vllm_sweep.json" \
      --sweep "SGLang 7B-1M A800x4=data/.../sglang_sweep.json" \
      --table3-sweep "vLLM 7B-1M A800x4" \
      --extra-point data/.../vllm_65k.json --profile data/.../short_profile.json \
      --out baselines.json
"""
import argparse
import json

import numpy as np
from sklearn.ensemble import RandomForestRegressor

L1, L2, L3 = 131072, 262144, 524288


def rel(pred, meas):
    return float((pred - meas) / meas)


def load_points(path, key=None):
    """{length: decode_s} from a single_stream_client JSON list. `key` (dotted path,
    e.g. "raw_points.on") selects a sub-list when the file is a dict."""
    rows = json.load(open(path))
    if isinstance(rows, dict):
        if key:
            for k in key.split("."):
                rows = rows[k]
        else:
            rows = next(v for v in rows.values() if isinstance(v, list))
    pts = {}
    for r in rows:
        if r.get("error"):
            continue
        L = int(r.get("completion_tokens") or r["target"])
        pts.setdefault(L, []).append(float(r["decode_s"]))
    return {L: float(np.mean(v)) for L, v in sorted(pts.items())}


def fit_linear(L, T):
    L = np.asarray(L, float); T = np.asarray(T, float)
    return {"c": float((L * T).sum() / (L * L).sum())}


def pred_linear(f, L):
    return f["c"] * L


def fit_ours(L, T):
    L = np.asarray(L, float)
    beta = np.linalg.lstsq(np.stack([L, L ** 2], 1), np.asarray(T, float), rcond=None)[0]
    return {"c": float(beta[0]), "d": float(beta[1])}


def pred_ours(f, L):
    return f["c"] * L + f["d"] * L ** 2


def fit_quad3(L, T):
    L = np.asarray(L, float)
    A = np.stack([np.ones_like(L), L, L ** 2], 1)
    beta, _, rank, _ = np.linalg.lstsq(A, np.asarray(T, float), rcond=None)
    return {"a": float(beta[0]), "b": float(beta[1]), "c": float(beta[2]), "identified": bool(rank == 3)}


def pred_quad3(f, L):
    return f["a"] + f["b"] * L + f["c"] * L ** 2


def make_rf(seed=0):
    # bootstrap=False so every tree sees every profiled sample; with one feature the
    # forest acts as a piecewise-constant interpolator of the profiled step time.
    return RandomForestRegressor(n_estimators=200, bootstrap=False, min_samples_leaf=1,
                                 random_state=seed, n_jobs=1)


def rf_from_profile(profile):
    """Train on profiled per-step time of short requests: the finite difference of
    cumulative decode time between consecutive profile lengths (origin included),
    placed at the longer length of each interval."""
    Ls = sorted(profile)
    X, y, prevL, prevT = [], [], 0, 0.0
    for L in Ls:
        X.append(float(L)); y.append((profile[L] - prevT) / (L - prevL))
        prevL, prevT = L, profile[L]
    X = np.array(X); y = np.array(y)
    return make_rf().fit(X.reshape(-1, 1), y), X, y


def rf_total(rf, L):
    pos = np.arange(1, L + 1, dtype=float)
    return float(rf.predict(pos.reshape(-1, 1)).sum())


def table2(pts):
    cal = [L1, L2]
    f_lin = fit_linear(cal, [pts[l] for l in cal]); f_ours = fit_ours(cal, [pts[l] for l in cal])
    rows = {}
    for L, T in pts.items():
        if L in cal:
            continue
        pl, po = float(pred_linear(f_lin, L)), float(pred_ours(f_ours, L))
        rows[str(L)] = dict(measured_s=T, linear_pred_s=pl, linear_err=rel(pl, T),
                            ours_pred_s=po, ours_err=rel(po, T))
    return dict(calibration=cal, linear=f_lin, ours=f_ours, heldout=rows)


def table3(pts, extra, profile):
    allpts = dict(pts); allpts.update(extra or {})
    targets = sorted(L for L in allpts if L not in (L1, L2))
    f_lin = fit_linear([L1, L2], [pts[L1], pts[L2]])
    f_ours = fit_ours([L1, L2], [pts[L1], pts[L2]])
    out = {"lengths": targets, "predictors": {}}
    out["predictors"]["linear"] = dict(calibration=[L1, L2], coefs=f_lin,
                                       err={str(L): rel(pred_linear(f_lin, L), allpts[L]) for L in targets})
    if L3 in pts:
        f_q3 = fit_quad3([L1, L2, L3], [pts[L1], pts[L2], pts[L3]])
        out["predictors"]["quad3"] = dict(calibration=[L1, L2, L3], coefs=f_q3,
                                          err={str(L): (None if L == L3 else rel(pred_quad3(f_q3, L), allpts[L]))
                                               for L in targets})
    if profile:
        rf, X, y = rf_from_profile(profile)
        out["predictors"]["rf"] = dict(train_lengths=X.astype(int).tolist(), step_time_samples_s=y.tolist(),
                                       err={str(L): rel(rf_total(rf, L), allpts[L]) for L in targets})
    out["predictors"]["ours"] = dict(calibration=[L1, L2], coefs=f_ours,
                                     err={str(L): rel(pred_ours(f_ours, L), allpts[L]) for L in targets})
    return out


def main():
    ap = argparse.ArgumentParser(description="Held-out prediction tables for the decode-time model.")
    ap.add_argument("--sweep", action="append", required=True, metavar="NAME=JSON",
                    help="ultra-long sweep (repeatable); must contain 131072 and 262144")
    ap.add_argument("--table3-sweep", default=None, help="NAME of the sweep used for Table 3")
    ap.add_argument("--extra-point", default=None, help="JSON with an additional held-out point (e.g. 65K)")
    ap.add_argument("--profile", default=None, help="JSON with short single-request points for the forest")
    ap.add_argument("--profile-key", default=None, help="dotted key of the sub-list if the profile file is a dict")
    ap.add_argument("--profile-max-len", type=int, default=4096,
                    help="train the forest only on profile lengths up to this value (Vidur's own regime)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    sweeps = {s.split("=", 1)[0]: load_points(s.split("=", 1)[1]) for s in a.sweep}
    result = {"error_convention": "(predicted - measured) / measured", "table2": {}}
    print("Table 2: calibrated on 131K and 262K")
    for name, pts in sweeps.items():
        t = table2(pts)
        result["table2"][name] = t
        for L, r in t["heldout"].items():
            print(f"  {name:24s} {int(L):>8d}  measured {r['measured_s']:9.0f} s  linear {r['linear_pred_s']:9.0f} s "
                  f"({r['linear_err']*100:+6.1f}%)  ours {r['ours_pred_s']:9.0f} s ({r['ours_err']*100:+6.1f}%)")
    if a.table3_sweep:
        extra = load_points(a.extra_point) if a.extra_point else None
        prof = load_points(a.profile, a.profile_key) if a.profile else None
        if prof:
            prof = {L: T for L, T in prof.items() if L <= a.profile_max_len}
        t3 = table3(sweeps[a.table3_sweep], extra, prof)
        result["table3"] = dict(sweep=a.table3_sweep, **t3)
        print(f"\nTable 3 on {a.table3_sweep}")
        print("  " + " " * 8 + "".join(f"{L:>10d}" for L in t3["lengths"]))
        for p, v in t3["predictors"].items():
            cells = "".join(f"{'cal.':>10s}" if v['err'][str(L)] is None else f"{v['err'][str(L)]*100:+9.1f}%"
                            for L in t3["lengths"])
            print(f"  {p:8s}{cells}")
    if a.out:
        json.dump(result, open(a.out, "w"), indent=1)
        print("\nwrote", a.out)


if __name__ == "__main__":
    main()
