# -*- coding: utf-8 -*-
"""WildChat adapter (allenai/WildChat-1M).

Each row holds a multi-turn conversation under ``conversation``. We flatten it
to (last user message, last assistant message), so the sampler can treat
WildChat as an ordinary chat workload.
"""
from __future__ import annotations

from ._common import cli_parser, count_tokens, iter_hf_rows, load_tokenizer, prompt_sha256, write_rows


def extract_pair(ex: dict) -> tuple[str, str]:
    conv = ex.get("conversation") or ex.get("messages") or []
    last_user = ""
    last_assistant = ""
    for m in conv:
        role = (m.get("role") or m.get("from") or "").lower()
        content = m.get("content") or m.get("value") or ""
        if role in ("user", "human"):
            last_user = str(content)
        elif role in ("assistant", "gpt"):
            last_assistant = str(content)
    return last_user, last_assistant


def materialize(tokenizer_path: str, src: str, out_csv: str, limit: int | None = None,
                name: str = "wildchat") -> int:
    tok = load_tokenizer(tokenizer_path)
    rows = []
    for i, ex in iter_hf_rows(src):
        prompt, answer = extract_pair(ex)
        if not prompt.strip():
            continue
        rows.append({
            "dataset": name,
            "prompt_text": prompt,
            "answer_text": answer,
            "prompt_len": count_tokens(tok, prompt),
            "answer_len": count_tokens(tok, answer),
            "source_row": i,
            "prompt_sha256": prompt_sha256(prompt),
        })
        if limit and len(rows) >= limit:
            break
    return write_rows(out_csv, rows, session_aware=False)


def main():
    ap = cli_parser("wildchat")
    args = ap.parse_args()
    n = materialize(args.tokenizer, args.src, args.out, limit=args.limit)
    print(f"[wildchat] wrote {n} rows -> {args.out}")


if __name__ == "__main__":
    main()
