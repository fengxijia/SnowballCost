# -*- coding: utf-8 -*-
"""LMSYS-Chat-1M adapter (lmsys/lmsys-chat-1m, gated: accept the terms on the
Hugging Face page and log in first). Same flattening as the WildChat adapter.
"""
from __future__ import annotations

from ._common import cli_parser
from .wildchat import materialize as _materialize


def main():
    ap = cli_parser("lmsys_chat1m")
    args = ap.parse_args()
    n = _materialize(args.tokenizer, args.src, args.out, limit=args.limit, name="lmsys_chat1m")
    print(f"[lmsys_chat1m] wrote {n} rows -> {args.out}")


if __name__ == "__main__":
    main()
