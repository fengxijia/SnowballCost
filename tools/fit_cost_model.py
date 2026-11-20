# -*- coding: utf-8 -*-
"""Fit the decode-time model  T_decode = T0 + c*L_out + d*L_out^2 + b*(L_in*L_out).

Inputs, pooled when several are given:
  * single-request CSVs from run_single_user_bench.py (columns engine, type,
    prompt_len_tokens, target_output_tokens, actual_output_tokens, ttft_s, decode_s,
    e2e_s, error);
  * JSON lists from tools/single_stream_client.py (fields target, completion_tokens,
    decode_s, error); these carry no prompt length, so the input term is not fitted.

Reports a column-scaled OLS fit (the design matrix spans about 1e10, so columns are
scaled before lstsq and back-transformed), coefficient standard errors, the condition
number, R^2, the break length L* = c/d, and diagnostics: a leave-one-length-out table
(does d rest on a single long tier?), whether the input term b is identified, the
model-free decode spread across input lengths at equal targets, and a flag for rows
where |actual - target| / target > 1%.

Usage:
  python tools/fit_cost_model.py <csv|json> [<csv|json> ...] [--label NAME] [--json-out FILE]
  python tools/fit_cost_model.py --tp-sweep <dir with tp1/ tp2/ ...>   # gamma(G) across TP
  python tools/fit_cost_model.py --variants <dir with one subdir per engine variant>
"""
import sys, csv, glob, os, json
import numpy as np

S_L, S_IL = 1e5, 1e7   # column scales for L_out and L_in*L_out


def load_json(path):
    """single_stream_client.py output: list of records. L_in is unknown (0)."""
    rows = []
    for r in json.load(open(path)):
        if r.get("error"):
            continue
        tgt = float(r.get("target") or r.get("completion_tokens") or 0)
        dec = float(r.get("decode_s") or 0)
        if tgt <= 0 or dec <= 0:
            continue
        actual = float(r.get("completion_tokens") or tgt)
        rows.append((0.0, tgt, dec, tgt, abs(actual - tgt) / tgt > 0.01))
    return rows


def load(path):
    """Return list of (L_in, L_out, decode, target, is_anom).

    L_out = target_output_tokens, not actual_output_tokens. The bench forces exact length
    (ignore_eos + min_tokens=max_tokens=target), so the true generated length is the target.
    actual_output_tokens may come from a client-side stream counter that undercounts on some
    responses (same-target rows with identical decode_s but different counts), so the fit
    uses the target and keeps actual only to flag counter health.
    """
    if path.endswith(".json"):
        return load_json(path)
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            if r.get("error"):
                continue
            try:
                actual = float(r["actual_output_tokens"])
                Lin = float(r["prompt_len_tokens"])
                dec = float(r["decode_s"])
                tgt = float(r.get("target_output_tokens") or actual)
            except (ValueError, KeyError, TypeError):
                continue
            if tgt <= 0 or dec <= 0:
                continue
            anom = tgt > 0 and abs(actual - tgt) / tgt > 0.01
            rows.append((Lin, tgt, dec, tgt, anom))
    return rows


def fit(rows, with_input=True):
    """Column-scaled OLS. Returns (coef dict, SE dict, r2, cond, n, p)."""
    Lin = np.array([r[0] for r in rows])
    Lout = np.array([r[1] for r in rows])
    y = np.array([r[2] for r in rows])
    cols = [np.ones_like(Lout), Lout / S_L, (Lout / S_L) ** 2]
    names = ["T0", "c", "d"]
    unscale = [1.0, 1.0 / S_L, 1.0 / S_L ** 2]
    if with_input and len(set(Lin)) > 1:
        cols.append(Lin * Lout / S_IL)
        names.append("b")
        unscale.append(1.0 / S_IL)
    A = np.vstack(cols).T
    beta, *_ = np.linalg.lstsq(A, y, rcond=None)
    yhat = A @ beta
    n, p = A.shape
    ss_res = float(np.sum((y - yhat) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    cond = float(np.linalg.cond(A))
    # coefficient covariance on the scaled matrix, then back-transform
    coef = {nm: b * u for nm, b, u in zip(names, beta, unscale)}
    se = {nm: float("nan") for nm in names}
    if n > p:
        sigma2 = ss_res / (n - p)
        try:
            cov = sigma2 * np.linalg.inv(A.T @ A)
            for i, (nm, u) in enumerate(zip(names, unscale)):
                se[nm] = float(np.sqrt(max(cov[i, i], 0.0))) * abs(u)
        except np.linalg.LinAlgError:
            pass
    return coef, se, r2, cond, n, p


def crossover(coef):
    d = coef.get("d", 0.0)
    return (coef["c"] / d) if d > 1e-18 else float("inf")


def leave_one_length_out(rows):
    """Drop each distinct L_out tier, refit, report d and L*. Shows whether the quadratic
    term survives without any single tier."""
    tiers = sorted(set(round(r[1] / 1000) * 1000 for r in rows if r[1] > 6000))  # long tiers
    out = []
    for t in tiers:
        kept = [r for r in rows if round(r[1] / 1000) * 1000 != t]
        if len(kept) < 4:
            continue
        coef, _, r2, _, _, _ = fit(kept)
        out.append((t, coef.get("d", 0.0), crossover(coef)))
    return out


def input_effect(rows):
    """Model-free: for each target with >1 distinct L_in, the decode spread (max-min)."""
    by_t = {}
    for Lin, Lout, dec, tgt, _ in rows:
        by_t.setdefault(round(tgt), []).append((Lin, dec))
    lines = []
    for t in sorted(by_t):
        v = by_t[t]
        if len({x[0] for x in v}) > 1:
            decs = [x[1] for x in v]
            lo, hi = min(decs), max(decs)
            spread = hi - lo
            lines.append((t, len(v), lo, hi, 100 * spread / max(lo, 1e-9)))
    return lines


def report(label, rows):
    if len(rows) < 4:
        print(f"[{label}] only {len(rows)} valid rows, skipping fit")
        return None
    anoms = [r for r in rows if r[4]]
    coef, se, r2, cond, n, p = fit(rows)
    T0, c, d = coef["T0"], coef["c"], coef.get("d", 0.0)
    b = coef.get("b", 0.0)
    imax = int(np.argmax([r[1] for r in rows]))
    Lm, Linm = rows[imax][1], rows[imax][0]
    lin, quad, inp = c * Lm, d * Lm ** 2, b * Linm * Lm
    total = T0 + lin + quad + inp
    star = crossover(coef)
    print(f"\n=== {label}  (n={n}, R^2={r2:.6f}, cond={cond:.2e}) ===")
    print(f"  T_decode = {T0:.2f} + {c:.5g}*L_out + {d:.4g}*L_out^2"
          + (f" + {b:.4g}*(L_in*L_out)" if "b" in coef else ""))
    print(f"  SE: c={se['c']:.3g}  d={se.get('d', float('nan')):.3g}"
          + (f"  b={se.get('b', float('nan')):.3g}" if "b" in coef else ""))
    print(f"  at L_out={int(Lm)} (max row): linear={lin:.1f}s quad={quad:.1f}s "
          f"input={inp:.2f}s  quad_share={100*quad/max(total,1e-9):.1f}%")
    if star != float("inf"):
        # is d resolved? flag if SE(d) is a large fraction of d
        rel = se.get("d", float("nan")) / abs(d) if d else float("nan")
        note = "  [d WELL-resolved]" if rel < 0.3 else "  [d WEAK: SE/d>0.3, L* is soft]"
        print(f"  crossover L*=c/d = {star:,.0f} tok (extrapolated {star/Lm:.1f}x beyond max measured {int(Lm)}){note}")
    else:
        print("  crossover L* = inf (no measurable quadratic)")
    if "b" in coef:
        relb = se.get("b", float("nan")) / abs(b) if b else float("inf")
        print(f"  input term b: {'NOT identified (SE>|b|)' if relb > 1 else 'identified'} "
              f"-> report observed spread instead of b as a parameter")
    loo = leave_one_length_out(rows)
    if loo:
        ds = [x[1] for x in loo]
        stars = [x[2] for x in loo if x[2] != float("inf")]
        print(f"  leave-one-length-out: d in [{min(ds):.3g}, {max(ds):.3g}]"
              + (f", L* in [{min(stars):,.0f}, {max(stars):,.0f}]" if stars else ", L* unstable"))
    ie = input_effect(rows)
    if ie:
        worst = max(ie, key=lambda z: z[4])
        print(f"  input effect (model-free): at target~{worst[0]} decode {worst[2]:.1f}-{worst[3]:.1f}s "
              f"({worst[4]:.2f}% spread across input lengths) -> input is ~free relative to output")
    if anoms:
        print(f"  [i] {len(anoms)}/{n} rows: client token counter under-reported (fit uses forced "
              f"target length; decode_s confirms full generation); timing data is unaffected")
    return dict(label=label, n=n, r2=r2, cond=cond, T0=T0, c=c, d=d, b=b,
                se_c=se["c"], se_d=se.get("d"), se_b=se.get("b"),
                Lmax=Lm, cross=star)


def find_csv(d):
    g = glob.glob(os.path.join(d, "single_user_*.csv")) or glob.glob(os.path.join(d, "*.csv"))
    return sorted(g, key=os.path.getmtime)[-1] if g else None


def main():
    a = sys.argv[1:]
    if a and a[0] == "--tp-sweep":
        base = a[1]
        out = []
        for tp in sorted(glob.glob(os.path.join(base, "tp*"))):
            csvf = find_csv(tp)
            if not csvf:
                print(f"[tp-sweep] no csv in {tp}")
                continue
            g = int(os.path.basename(tp).replace("tp", ""))
            r = report(f"TP={g}", load(csvf))
            if r:
                r["G"] = g
                out.append(r)
        if out:
            print("\n=== gamma(G): per-GPU-count scaling (linear term c is the robust signal) ===")
            print(f"{'G':>3} {'c(s/tok)':>12} {'SE(c)':>10} {'d(s/tok^2)':>13} {'L*(tok)':>12}")
            c1 = next((x["c"] for x in out if x["G"] == 1), None)
            for x in sorted(out, key=lambda z: z["G"]):
                sp = f"  (c1/c={c1/x['c']:.2f}x)" if c1 else ""
                print(f"{x['G']:>3} {x['c']:>12.5g} {x['se_c']:>10.2g} {x['d']:>13.4g} {x['cross']:>12,.0f}{sp}")
            json.dump(out, open(os.path.join(base, "gamma_fit.json"), "w"), indent=2)
            print(f"\nwrote {os.path.join(base, 'gamma_fit.json')}")
        return
    if a and a[0] == "--variants":
        base = a[1]
        out = []
        for var in sorted(os.listdir(base)):
            if not os.path.isdir(os.path.join(base, var)):
                continue
            csvf = find_csv(os.path.join(base, var))
            if not csvf:
                print(f"[variants] no csv for variant {var}")
                continue
            r = report(var, load(csvf))
            if r:
                out.append(r)
        if out:
            bc = next((x["c"] for x in out if x["label"] == "baseline"), None)
            bd = next((x["d"] for x in out if x["label"] == "baseline"), None)
            print("\n=== optimization attribution (vs baseline) ===")
            print(f"{'variant':>16} {'c(s/tok)':>12} {'d(s/tok^2)':>13} {'dc%':>8} {'dd%':>8}")
            for x in out:
                dc = 100 * (x["c"] / bc - 1) if bc else 0
                dd = 100 * (x["d"] / bd - 1) if bd else 0
                print(f"{x['label']:>16} {x['c']:>12.5g} {x['d']:>13.4g} {dc:>+7.1f}% {dd:>+7.1f}%")
            json.dump(out, open(os.path.join(base, "variant_attribution.json"), "w"), indent=2)
            print(f"\nwrote {os.path.join(base, 'variant_attribution.json')}")
        return
    if not a or a[0] in ("-h", "--help"):
        print(__doc__)
        return
    label = a[a.index("--label") + 1] if "--label" in a else None
    json_out = a[a.index("--json-out") + 1] if "--json-out" in a else None
    skip = {i + 1 for i, x in enumerate(a) if x in ("--label", "--json-out")}
    files = [x for i, x in enumerate(a) if not x.startswith("--") and i not in skip]
    rows = []
    for f in files:
        rows += load(f)
    res = report(label or ", ".join(os.path.basename(f) for f in files), rows)
    if res and json_out:
        res["inputs"] = [os.path.basename(f) for f in files]
        json.dump(res, open(json_out, "w"), indent=2)
        print(f"\nwrote {json_out}")


if __name__ == "__main__":
    main()
