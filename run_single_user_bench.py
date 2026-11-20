#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_single_user_bench.py
------------------------
Single-request inference benchmark across HF (eager / FA2), vLLM, and SGLang.
One request at a time, sequentially, after a two-request warmup. Every request
sets ignore_eos and min_tokens == max_tokens, so the engine decodes exactly the
target length. Writes one CSV row per request (schema in DATA.md).

Usage examples
--------------
  # HuggingFace eager
  python run_single_user_bench.py --engine hf_eager --model <model> \
      --lengths_csv dataset/lengths_wildchat_tokens.csv --max_ctx 131072

  # vLLM (server must be running), explicit length ladder, penalty switched off
  python run_single_user_bench.py --engine vllm --model <model> \
      --endpoint http://localhost:8000 \
      --lengths_csv dataset/lengths_wildchat_tokens.csv --max_ctx 131072 \
      --normal-targets 1000,2000,3000,4000,5000 \
      --elephant-targets 5000,36000,67000,98000,128000 \
      --extra-body '{"repetition_penalty": 1.0}'
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
from datetime import datetime
from pathlib import Path

import pandas as pd
from transformers import AutoTokenizer

# ----------------------------------------------------------------------
# Data-point selection (deterministic, engine-independent)
# ----------------------------------------------------------------------

NORMAL_TARGETS = [500, 1500, 2500, 3500, 4500]        # output tokens
ELEPHANT_RATIOS = [0.1, 0.3, 0.5, 0.7, 0.9]           # fraction of max_ctx


def _source_row(row):
    v = row.get("source_row") if hasattr(row, "get") else None
    return int(v) if v is not None and pd.notna(v) else None


def _prompt_id_fields(pt: dict) -> dict:
    """Identify the prompt without writing its text."""
    return dict(source_row=pt.get("source_row"),
                prompt_sha256=hashlib.sha256(pt["prompt_text"].encode("utf-8")).hexdigest())


def select_data_points(csv_path: str, max_ctx: int,
                       normal_targets: list[int] | None = None,
                       elephant_targets: list[int] | None = None) -> list[dict]:
    """Return 10 data points: 5 normal + 5 elephant.

    Normal: pick the row whose *answer_len* is closest to each target.
    Elephant: pick the shortest prompts and compute output budget.

    ``normal_targets`` / ``elephant_targets`` override the module defaults with an
    explicit absolute-token ladder. Row-selection logic is unchanged, so the
    prompts stay the same for a given CSV.
    """
    df = pd.read_csv(csv_path)
    df = df[(df["prompt_len"] > 0) & (df["answer_len"] > 0)].reset_index(drop=True)

    points: list[dict] = []
    used_indices: set[int] = set()

    # --- Normal -----------------------------------------------------------
    for target in (normal_targets if normal_targets else NORMAL_TARGETS):
        idx = (df["answer_len"] - target).abs().idxmin()
        row = df.iloc[idx]
        points.append(dict(
            type="normal",
            prompt_text=str(row["prompt_text"]),
            prompt_len_tokens=int(row["prompt_len"]),
            target_output_tokens=target,
            source_row=_source_row(row),
        ))
        used_indices.add(idx)

    # --- Elephant ---------------------------------------------------------
    ele_ladder = elephant_targets if elephant_targets else ELEPHANT_RATIOS
    shortest = df.nsmallest(len(ele_ladder) + 10, "prompt_len")
    shortest = shortest[~shortest.index.isin(used_indices)].reset_index(drop=True)

    for i, ratio in enumerate(ele_ladder):
        target_output = int(ratio) if elephant_targets else int(ratio * max_ctx)
        row = shortest.iloc[i % len(shortest)]
        prompt_len = int(row["prompt_len"])
        safety = 64
        if prompt_len + target_output + safety > max_ctx:
            target_output = max_ctx - prompt_len - safety
        if target_output <= 0:
            continue
        points.append(dict(
            type="elephant",
            prompt_text=str(row["prompt_text"]),
            prompt_len_tokens=prompt_len,
            target_output_tokens=target_output,
            source_row=_source_row(row),
        ))

    return points


# ----------------------------------------------------------------------
# HF benchmark
# ----------------------------------------------------------------------

def run_hf_benchmark(
    points: list[dict],
    model_path: str,
    attn_impl: str,
    max_ctx: int,
    out_path: Path,
    dtype: str = "float16",
) -> list[dict]:
    import torch
    from src.hf_engine import HFEngine

    engine_name = "hf_eager" if attn_impl == "eager" else "hf_fa2"
    torch_dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16,
                   "float32": torch.float32}[dtype]
    print(f"HF dtype: {dtype}")
    engine = HFEngine(model_path, attn_implementation=attn_impl, dtype=torch_dtype)
    engine.warmup()

    # Sort ascending by target for fail-fast on OOM
    indexed = sorted(enumerate(points), key=lambda x: x[1]["target_output_tokens"])
    results: list[dict | None] = [None] * len(points)
    oom_hit = False

    for orig_idx, pt in indexed:
        if oom_hit:
            results[orig_idx] = dict(
                engine=engine_name, type=pt["type"], **_prompt_id_fields(pt),
                prompt_len_tokens=pt["prompt_len_tokens"],
                target_output_tokens=pt["target_output_tokens"],
                actual_output_tokens=0,
                ttft_s=float("nan"), decode_s=float("nan"), e2e_s=float("nan"),
                error="CUDA OOM (skipped)",
            )
            continue

        print(f"  [{orig_idx + 1}/{len(points)}] type={pt['type']}  "
              f"target_output={pt['target_output_tokens']}")
        r = engine.generate_with_timing(
            pt["prompt_text"], pt["target_output_tokens"], max_ctx,
        )

        results[orig_idx] = dict(
            engine=engine_name, type=pt["type"], **_prompt_id_fields(pt),
            prompt_len_tokens=r.get("prompt_len_tokens", pt["prompt_len_tokens"]),
            target_output_tokens=pt["target_output_tokens"],
            actual_output_tokens=r.get("actual_output_tokens", 0),
            ttft_s=r.get("ttft_s", float("nan")),
            decode_s=r.get("decode_s", float("nan")),
            e2e_s=r.get("e2e_s", float("nan")),
            error=r.get("error"),
        )

        if r.get("error") == "CUDA OOM":
            oom_hit = True
            print(f"  OOM at target={pt['target_output_tokens']}. "
                  "Skipping remaining larger sizes.")

        # Incremental save
        done = [x for x in results if x is not None]
        pd.DataFrame(done).to_csv(out_path, index=False)

    return results  # type: ignore[return-value]


# ----------------------------------------------------------------------
# Server benchmark (vLLM / SGLang)
# ----------------------------------------------------------------------

async def run_server_benchmark(
    points: list[dict],
    engine: str,
    endpoint: str,
    model: str,
    tokenizer: AutoTokenizer,
    out_path: Path,
    extra_body: dict | None = None,
) -> list[dict]:
    from src.engines import OpenAICompatClient

    client = OpenAICompatClient(endpoint, model, use_chat=True)

    # Warmup
    print("Warming up server (2 requests) ...")
    for _ in range(2):
        await client.generate_with_timing(
            "Hello, how are you?",
            {"temperature": 0.0, "max_tokens": 64, "min_tokens": 64,
             "ignore_eos": True},
        )
    print("Warmup done.")

    results: list[dict] = []
    for i, pt in enumerate(points):
        print(f"  [{i + 1}/{len(points)}] type={pt['type']}  "
              f"target_output={pt['target_output_tokens']}")

        gen_args = dict(
            temperature=0.0,
            max_tokens=pt["target_output_tokens"],
            min_tokens=pt["target_output_tokens"],
            ignore_eos=True,
            stream_options={"include_usage": True},
        )
        if extra_body:
            gen_args.update(extra_body)

        try:
            timing = await client.generate_with_timing(pt["prompt_text"], gen_args)
            output_text = timing.get("output_text", "")
            # Prefer the server's own completion_tokens. Re-tokenising the detokenised
            # text is lossy and would corrupt any cost fit keyed on output length.
            actual_tokens = timing.get("completion_tokens")
            if actual_tokens is None:
                actual_tokens = (
                    len(tokenizer.encode(output_text, add_special_tokens=False))
                    if tokenizer and output_text else 0
                )
            results.append(dict(
                engine=engine, type=pt["type"], **_prompt_id_fields(pt),
                prompt_len_tokens=pt["prompt_len_tokens"],
                target_output_tokens=pt["target_output_tokens"],
                actual_output_tokens=actual_tokens,
                retokenized_output_tokens=(
                    len(tokenizer.encode(output_text, add_special_tokens=False))
                    if tokenizer and output_text else 0
                ),
                server_prompt_tokens=timing.get("prompt_tokens"),
                ttft_s=timing.get("ttft_c", float("nan")),
                decode_s=timing.get("decode_c", float("nan")),
                e2e_s=timing.get("e2e_c", float("nan")),
                error=None,
            ))
        except Exception as exc:
            results.append(dict(
                engine=engine, type=pt["type"], **_prompt_id_fields(pt),
                prompt_len_tokens=pt["prompt_len_tokens"],
                target_output_tokens=pt["target_output_tokens"],
                actual_output_tokens=0,
                ttft_s=float("nan"), decode_s=float("nan"), e2e_s=float("nan"),
                error=str(exc),
            ))

        # Incremental save
        pd.DataFrame(results).to_csv(out_path, index=False)

    return results


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Single-user inference benchmark: HF / vLLM / SGLang")
    parser.add_argument("--engine", required=True,
                        choices=["hf_eager", "hf_fa2", "vllm", "sglang"])
    parser.add_argument("--model", required=True,
                        help="Model name or local path")
    parser.add_argument("--endpoint", default=None,
                        help="Server URL (required for vllm/sglang)")
    parser.add_argument("--lengths_csv", required=True,
                        help="Path to lengths_*_tokens.csv")
    parser.add_argument("--max_ctx", type=int, required=True)
    parser.add_argument("--out_dir", default="out/single_user")
    parser.add_argument("--sampled-input", dest="sampled_input", action="store_true",
                        help="Sample elephant input lengths from the real (short) prompt "
                             "distribution (k per L_out) instead of always the shortest "
                             "prompt, so the cost model can fit the input term.")
    parser.add_argument("--k-per-target", dest="k_per_target", type=int, default=3,
                        help="With --sampled-input: how many input-length samples per L_out "
                             "target (3 to study the input term, 1 when the input is held fixed).")
    parser.add_argument("--normal-targets", dest="normal_targets", default=None,
                        help="Comma-separated absolute output-token ladder for the normal "
                             "segment, e.g. '1000,2000,3000,4000,5000'. Overrides the "
                             "NORMAL_TARGETS default; prompt selection is unchanged.")
    parser.add_argument("--elephant-targets", dest="elephant_targets", default=None,
                        help="Comma-separated absolute output-token ladder for the elephant "
                             "segment, e.g. '5000,36000,67000,98000,128000'. Overrides the "
                             "ELEPHANT_RATIOS fractions-of-max_ctx default.")
    parser.add_argument("--hf-dtype", dest="hf_dtype", default="float16",
                        choices=["float16", "bfloat16", "float32"],
                        help="Weight dtype for the HF engines. Pass bfloat16 to match what "
                             "vLLM/SGLang serve so a cross-engine comparison is not confounded "
                             "by dtype.")
    parser.add_argument("--extra-body", dest="extra_body", default=None,
                        help="JSON object merged into every server request body, e.g. "
                             "'{\"repetition_penalty\": 1.0}' (vllm/sglang only).")
    args = parser.parse_args()
    extra_body = json.loads(args.extra_body) if args.extra_body else None

    def _parse_ladder(s):
        return [int(x) for x in s.split(",") if x.strip()] if s else None

    normal_targets = _parse_ladder(args.normal_targets)
    elephant_targets = _parse_ladder(args.elephant_targets)

    # ---- Select data points (deterministic, engine-independent) ----
    if args.sampled_input:
        if normal_targets or elephant_targets:
            parser.error("--normal-targets/--elephant-targets are not supported with "
                         "--sampled-input (that selector has its own ladder)")
        from tools.select_data_points_sampled import select_data_points_sampled_input
        points = select_data_points_sampled_input(args.lengths_csv, args.max_ctx,
                                                   k_per_target=args.k_per_target, seed=2025)
    else:
        points = select_data_points(args.lengths_csv, args.max_ctx,
                                    normal_targets=normal_targets,
                                    elephant_targets=elephant_targets)
    n_normal = sum(1 for p in points if p["type"] == "normal")
    n_elephant = sum(1 for p in points if p["type"] == "elephant")
    print(f"Selected {len(points)} data points "
          f"({n_normal} normal, {n_elephant} elephant)")
    for pt in points:
        print(f"  {pt['type']:>8s}  prompt_len={pt['prompt_len_tokens']:>6d}  "
              f"target_output={pt['target_output_tokens']:>6d}")

    # ---- Output path ----
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_short = args.model.rstrip("/").split("/")[-1]
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = out_dir / f"single_user_{args.engine}_{model_short}_{timestamp}.csv"

    print(f"\nEngine : {args.engine}")
    print(f"Output : {out_path}\n")

    # ---- Run benchmark ----
    if args.engine in ("hf_eager", "hf_fa2"):
        attn_impl = "eager" if args.engine == "hf_eager" else "flash_attention_2"
        results = run_hf_benchmark(
            points, args.model, attn_impl, args.max_ctx, out_path,
            dtype=args.hf_dtype)
    else:
        if not args.endpoint:
            parser.error("--endpoint is required for vllm/sglang engines")
        tokenizer = AutoTokenizer.from_pretrained(
            args.model, trust_remote_code=True)
        results = asyncio.run(
            run_server_benchmark(
                points, args.engine, args.endpoint,
                args.model, tokenizer, out_path, extra_body=extra_body))

    # ---- Final save & summary ----
    df = pd.DataFrame(results)
    df.to_csv(out_path, index=False)
    print(f"\nDone. Results saved to {out_path}")
    for _, row in df.iterrows():
        status = ("OK" if pd.isna(row.get("error")) or row.get("error") is None
                  else row["error"])
        print(f"  {row['type']:>8s}  target={row['target_output_tokens']:>6d}  "
              f"actual={row['actual_output_tokens']:>6d}  "
              f"e2e={row['e2e_s']:.2f}s  [{status}]")


if __name__ == "__main__":
    main()
