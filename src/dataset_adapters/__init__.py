# -*- coding: utf-8 -*-
"""
src.dataset_adapters
--------------------
Adapters that build ``lengths_<name>_tokens.csv`` from a Hugging Face
dataset. Each adapter exposes ``materialize(tokenizer_path, src, out_csv, limit)``
plus a CLI entry point.

Output schema:
    dataset, prompt_text, answer_text, prompt_len, answer_len,
    source_row, prompt_sha256

``source_row`` is the row index in the dataset's train split (iteration order
of ``datasets.load_dataset``), and ``prompt_sha256`` is the sha256 of the UTF-8
prompt text. The load generator writes both into every request record so a
prompt can be re-fetched without redistributing its text.

Example::

    python -m src.dataset_adapters.wildchat \
        --tokenizer Qwen/Qwen2.5-72B-Instruct \
        --src allenai/WildChat-1M \
        --out dataset/lengths_wildchat_tokens.csv --limit 10000

Implemented adapters: wildchat, lmsys_chat1m
"""
from __future__ import annotations

ADAPTERS = ("wildchat", "lmsys_chat1m")

__all__ = ["ADAPTERS"]
