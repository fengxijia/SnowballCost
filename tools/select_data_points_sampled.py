# -*- coding: utf-8 -*-
"""
select_data_points_sampled: single-request input length is SAMPLED from the real
(short) input distribution instead of always taking the shortest prompt.

Alternative to run_single_user_bench.select_data_points (--sampled-input). Difference:
  - Normal points: unchanged (row picked by answer_len; its real prompt is used).
  - Elephant points: for each output-length target, draw K prompts whose lengths
    are sampled across the real short-input distribution (clipped so that
    prompt_len + target_out + safety <= max_ctx). This gives per-target L_in
    variation so the cost model can fit the input term
        T = T_prefill(L_in) + (c + b*L_in)*L_out + d*L_out^2.

Usage:
    from tools.select_data_points_sampled import select_data_points_sampled_input
    points = select_data_points_sampled_input(csv, max_ctx, k_per_target=3, seed=2025)
"""
from __future__ import annotations
import numpy as np
import pandas as pd

NORMAL_TARGETS = [500, 1500, 2500, 3500, 4500]
ELEPHANT_OUT_TARGETS_FRAC = [0.1, 0.3, 0.5, 0.7, 0.9]   # fraction of max_ctx


def _source_row(row):
    v = row.get("source_row")
    return int(v) if v is not None and pd.notna(v) else None


def select_data_points_sampled_input(csv_path: str, max_ctx: int,
                                     k_per_target: int = 3, seed: int = 2025,
                                     safety: int = 256) -> list[dict]:
    rng = np.random.default_rng(seed)
    df = pd.read_csv(csv_path)
    df = df[(df["prompt_len"] > 0) & (df["answer_len"] > 0)].reset_index(drop=True)

    points: list[dict] = []

    # --- Normal (unchanged): real prompt whose answer_len matches each target ---
    for target in NORMAL_TARGETS:
        idx = (df["answer_len"] - target).abs().idxmin()
        row = df.iloc[idx]
        points.append(dict(type="normal", prompt_text=str(row["prompt_text"]),
                           prompt_len_tokens=int(row["prompt_len"]),
                           target_output_tokens=int(target),
                           source_row=_source_row(row)))

    # --- Elephant: sample K real prompts per output target (varied short L_in) ---
    # Real short-input pool = prompts short enough to leave room for the biggest target.
    for frac in ELEPHANT_OUT_TARGETS_FRAC:
        target_out = int(frac * max_ctx)
        headroom = max_ctx - target_out - safety
        if headroom <= 16:
            continue
        # candidate prompts that fit this target; sample across their real length range
        pool = df[df["prompt_len"] <= headroom]
        if pool.empty:
            pool = df.nsmallest(50, "prompt_len")
        # stratified sample: pick k prompts spread across the pool's length quantiles
        qs = np.linspace(0.1, 0.9, num=k_per_target)
        lens = pool["prompt_len"].values.astype(float)
        for q in qs:
            tlen = np.quantile(lens, q)
            j = int(np.argmin(np.abs(lens - tlen)))
            row = pool.iloc[j]
            points.append(dict(type="elephant",
                               prompt_text=str(row["prompt_text"]),
                               prompt_len_tokens=int(row["prompt_len"]),
                               target_output_tokens=int(target_out),
                               source_row=_source_row(row)))
    return points


if __name__ == "__main__":
    import sys
    pts = select_data_points_sampled_input(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 131072)
    print(f"{len(pts)} points; elephant L_in range:",
          sorted({p['prompt_len_tokens'] for p in pts if p['type'] == 'elephant'}))
    for p in pts:
        print(f"  {p['type']:>8} L_in={p['prompt_len_tokens']:>6} L_out={p['target_output_tokens']:>7}")
