# -*- coding: utf-8 -*-
"""
sampler.py
-----------
Load "lengths_{dataset}_tokens.csv" and sample real prompts.
CSV columns: dataset, prompt_text, answer_text, prompt_len, answer_len, and
optionally source_row (row index in the original HF dataset split) and
prompt_sha256 (sha256 of the UTF-8 prompt_text).

Exposes:
  - load_prompts(csv_path) -> pd.DataFrame
  - sample_prompts(df, k, seed) -> List[dict] with
    {"prompt_text", "prompt_len", "dataset", "source_row", "prompt_sha256"}
"""
from __future__ import annotations
import hashlib
import pandas as pd
import numpy as np
from typing import List, Dict

def load_prompts(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    needed = {"dataset","prompt_text","prompt_len"}
    missing = needed - set(df.columns)
    if missing:
        raise ValueError(f"CSV missing columns: {missing}")
    # Drop empties
    df = df.dropna(subset=["prompt_text"]).copy()
    df["prompt_text"] = df["prompt_text"].astype(str)
    df = df[df["prompt_text"].str.strip() != ""]
    return df.reset_index(drop=True)

def sample_prompts(df: pd.DataFrame, k: int, seed: int) -> List[Dict]:
    rng = np.random.default_rng(seed)
    if k > len(df):
        idx = rng.choice(len(df), size=k, replace=True)
    else:
        idx = rng.choice(len(df), size=k, replace=False)
    picks = df.iloc[idx].copy()
    out = []
    for _, row in picks.iterrows():
        src = row.get("source_row")
        sha = row.get("prompt_sha256")
        if not isinstance(sha, str) or not sha:
            sha = hashlib.sha256(str(row["prompt_text"]).encode("utf-8")).hexdigest()
        out.append({
            "dataset": row["dataset"],
            "prompt_text": row["prompt_text"],
            "prompt_len": int(row.get("prompt_len", 0) or 0),
            "source_row": int(src) if src is not None and pd.notna(src) else None,
            "prompt_sha256": sha,
        })
    return out
