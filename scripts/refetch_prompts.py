#!/usr/bin/env python3
"""Re-fetch the prompt text behind released SnowballCost request records.

The released logs carry no prompt or response text, because WildChat-1M and
LMSYS-Chat-1M are distributed under their own terms. Records produced by the
released load generator carry two keys that point back to the source dataset:

  source_row     row index in the dataset's "train" split, in the iteration
                 order of datasets.load_dataset(<name>, split="train")
  prompt_sha256  sha256 hex digest of the UTF-8 prompt text, where the prompt
                 is the last user turn of the conversation

This script reads a released file (.ndjson, .json list, or .csv), collects the
records that carry either key, streams the source dataset once, and writes a
JSONL file with {request_id, source_row, prompt_sha256, prompt_text}.
Matching by prompt_sha256 is preferred; source_row is used when a record has
no hash. A row whose hash does not match the record's hash is reported and not
written.

Records without either key (all logs collected before these keys were added)
cannot be matched one by one. See DATA.md for how to regenerate those prompt
sets by re-running sampling with the documented seed.

LMSYS-Chat-1M is gated on the Hugging Face Hub, and WildChat-1M asks users to
accept its terms. Accept them on the Hub and authenticate with `huggingface-cli login` or the HF_TOKEN environment
variable; this script never reads or stores a token itself.

Usage:
  python scripts/refetch_prompts.py <released_file> --dataset wildchat \
      --out prompts.jsonl
  python scripts/refetch_prompts.py <released_file> --dataset lmsys --out p.jsonl
"""
import argparse
import csv
import hashlib
import json
import sys

HF_NAMES = {
    "wildchat": "allenai/WildChat-1M",
    "lmsys": "lmsys/lmsys-chat-1m",
    "lmsys_chat1m": "lmsys/lmsys-chat-1m",
}


def extract_last_user_turn(ex):
    """Same extraction as the released WildChat/LMSYS adapters."""
    conv = ex.get("conversation") or ex.get("messages") or []
    last_user = ""
    for m in conv:
        role = (m.get("role") or m.get("from") or "").lower()
        content = m.get("content") or m.get("value") or ""
        if role in ("user", "human"):
            last_user = str(content)
    return last_user


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_records(path):
    if path.endswith(".ndjson") or path.endswith(".jsonl"):
        with open(path, encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
    if path.endswith(".csv"):
        with open(path, encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, list) else [data]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("released_file")
    ap.add_argument("--dataset", required=True, choices=sorted(HF_NAMES))
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="train")
    args = ap.parse_args()

    records = load_records(args.released_file)
    by_hash, by_row = {}, {}
    for r in records:
        h = r.get("prompt_sha256") or None
        row = r.get("source_row")
        row = int(row) if row not in (None, "") else None
        if h:
            by_hash.setdefault(h, []).append(r)
        elif row is not None:
            by_row.setdefault(row, []).append(r)
    if not by_hash and not by_row:
        sys.exit("No record in this file carries prompt_sha256 or source_row; "
                 "it cannot be matched per record (see DATA.md).")

    from datasets import load_dataset  # imported late so --help works without it

    ds = load_dataset(HF_NAMES[args.dataset], split=args.split, streaming=True)
    found, mismatched = 0, 0
    remaining_hash = set(by_hash)
    with open(args.out, "w", encoding="utf-8") as out:
        for idx, ex in enumerate(ds):
            if not remaining_hash and idx > max(by_row, default=-1):
                break
            text = extract_last_user_turn(ex)
            if not text.strip():
                continue
            h = sha256_text(text)
            hits = []
            if h in remaining_hash:
                hits = by_hash[h]
                remaining_hash.discard(h)
            elif idx in by_row:
                hits = by_row[idx]
            for r in hits:
                want = r.get("prompt_sha256")
                if want and want != h:
                    mismatched += 1
                    continue
                out.write(json.dumps({
                    "request_id": r.get("request_id"),
                    "source_row": idx,
                    "prompt_sha256": h,
                    "prompt_text": text,
                }, ensure_ascii=False) + "\n")
                found += 1
    total = sum(len(v) for v in by_hash.values()) + sum(len(v) for v in by_row.values())
    print(f"matched {found} of {total} records; {mismatched} hash mismatches; "
          f"{len(remaining_hash)} hashes not found", file=sys.stderr)


if __name__ == "__main__":
    main()
