# -*- coding: utf-8 -*-
"""Shared utilities for dataset adapters."""
from __future__ import annotations

import argparse
import csv
import hashlib
import pathlib
from typing import Iterable, List, Optional, Sequence

from transformers import AutoTokenizer


COLUMNS_FLAT = ["dataset", "prompt_text", "answer_text", "prompt_len", "answer_len",
                "source_row", "prompt_sha256"]
COLUMNS_SESSION = COLUMNS_FLAT + ["session_id", "turn_id"]


def load_tokenizer(tokenizer_path: str):
    return AutoTokenizer.from_pretrained(tokenizer_path, use_fast=True, trust_remote_code=True)


def count_tokens(tok, text: Optional[str]) -> int:
    if not text:
        return 0
    return len(tok.encode(str(text), add_special_tokens=False))


def prompt_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def iter_hf_rows(src: str, split: str = "train"):
    """Yield (row_index, example) from a local `save_to_disk` directory or a
    Hugging Face dataset id. Row indices follow the split's iteration order."""
    from datasets import load_dataset, load_from_disk  # type: ignore
    p = pathlib.Path(src)
    if p.exists():
        ds = load_from_disk(str(p))
        ds = ds[split] if hasattr(ds, "keys") and split in ds else ds
    else:
        ds = load_dataset(src, split=split)
    for i, ex in enumerate(ds):
        yield i, ex


def write_rows(out_csv: str, rows: Iterable[dict], session_aware: bool = False) -> int:
    cols = COLUMNS_SESSION if session_aware else COLUMNS_FLAT
    out_path = pathlib.Path(out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with out_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
            n += 1
    return n


def cli_parser(name: str, *, requires_src: bool = True, session_aware: bool = False) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog=f"src.dataset_adapters.{name}")
    ap.add_argument("--tokenizer", required=True,
                    help="Tokenizer path or HF repo (used for token counts).")
    if requires_src:
        ap.add_argument("--src", required=True,
                        help="Hugging Face dataset id (e.g. allenai/WildChat-1M) or a local "
                             "datasets.save_to_disk directory.")
    ap.add_argument("--out", required=True, help="Output CSV path.")
    ap.add_argument("--limit", type=int, default=None,
                    help="Optional cap on number of rows for quick tests.")
    return ap
