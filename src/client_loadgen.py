# -*- coding: utf-8 -*-
"""
client_loadgen.py
-----------------
Concurrent load generator against vLLM / SGLang OpenAI-compatible servers.
It mixes normal requests (prompts and response lengths drawn from a real chat
dataset) with a fraction p_elephant of elephant requests whose output length is
a fraction eta of the remaining context window, and writes one NDJSON record
per request (see DATA.md for the schema).

  - Elephant target length is (max_ctx - prompt - safety) * eta, with eta set by
    `--elephant_output_ratio`; `--elephant-output-target` pins an explicit
    token count instead.
  - Normal requests either get a fixed cap (`--normal-output-mode fixed`,
    `--normal-output-target`) or an exact length sampled per request from the
    dataset's response-length distribution clipped at P99
    (`--normal-output-mode p99_sample`).
  - For reasoning models (`--model-class reasoning`), elephant requests run
    through a two-phase generation: phase 1 bans `</think>` so the thinking
    chain fills the budget, phase 2 continues from `<thinking> + </think>`
    with normal sampling so the final answer is natural-length.
  - `--extra-body` merges a JSON object into every request body, e.g.
    '{"repetition_penalty": 1.0}' to switch off a generation_config default.

Example (anchor multi-tenant cell)::

  python -m src.client_loadgen \
    --engine vllm --endpoint http://localhost:8000 \
    --model $MODEL --dataset wildchat \
    --lengths_csv ./dataset/lengths_wildchat_tokens.csv \
    --concurrency 500 --num_requests 1000 \
    --p_elephant 0.01 --elephant-output-ratio 1.0 \
    --normal-output-target 512 \
    --model-class chat --max_ctx 131072 \
    --seed 2025 --out_dir ./out/runs

Example (reasoning elephant, two-phase)::

  python -m src.client_loadgen \
    --engine vllm --endpoint http://localhost:8000 \
    --model $MODEL --dataset wildchat \
    --lengths_csv ./dataset/lengths_wildchat_tokens.csv \
    --model-class reasoning --end-of-think-token "</think>" \
    --reasoning-final-answer-budget 1024 \
    --p_elephant 0.01 --elephant-output-ratio 1.0 \
    --max_ctx 131072 --concurrency 32 --num_requests 200 \
    --seed 2025 --out_dir ./out/runs
"""
from __future__ import annotations

import argparse
import asyncio
import functools
import hashlib
import json
import math
import os
import pathlib
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm
from transformers import AutoTokenizer

from .arrival_processes import make_schedule
from .engines import OpenAICompatClient
from .kv_probe import poll_metrics_to_csv
from .sampler import load_prompts, sample_prompts
from .trace_schema import RequestRecord


# ---------------------------------------------------------------------------
# Filesystem helpers
# ---------------------------------------------------------------------------

def ensure_dir(p: str) -> None:
    pathlib.Path(p).mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Dataset / user-class resolution
# ---------------------------------------------------------------------------

# datasets.yaml lookup. Kept lazy so we do not require pyyaml at import time.
def _load_datasets_csv_map() -> Dict[str, str]:
    import yaml
    here = pathlib.Path(__file__).resolve().parent.parent
    cfg_path = pathlib.Path(os.environ.get("SNOWBALLCOST_DATASETS_YAML",
                                           here / "configs" / "datasets.yaml"))
    if not cfg_path.exists():
        return {}
    cfg = yaml.safe_load(cfg_path.read_text())
    return {k: v["csv"] for k, v in (cfg.get("datasets") or {}).items()}


def _parse_workload_mix(arg: Optional[str]) -> Optional[List[Dict[str, Any]]]:
    if not arg:
        return None
    mix = json.loads(arg)
    if not isinstance(mix, list) or not mix:
        raise ValueError("--workload-mix must be a non-empty JSON list")
    total = sum(float(e.get("weight", 0.0)) for e in mix)
    if total <= 0:
        raise ValueError("--workload-mix entries have zero total weight")
    for e in mix:
        e["weight"] = float(e["weight"]) / total
        e.setdefault("user_class", "normal")
    return mix


@functools.lru_cache(maxsize=8)
def _load_normal_length_population(dataset: str) -> Optional[np.ndarray]:
    """Load per-response token lengths for `dataset`, clipped at P99.

    Reads the `answer_len` column of `<dataset_dir>/lengths_<dataset>_tokens.csv`
    (dataset_dir defaults to ./dataset, override with SNOWBALLCOST_DATASET_DIR) and
    returns a 1-D numpy array of int lengths, with values > P99 clipped TO P99
    (so the per-request sampler stays within the realistic tail).

    Returns None if the CSV is not available, callers should fall back to the
    fixed `normal_output_target` cap in that case.
    """
    here = Path(__file__).resolve().parent.parent
    ds_dir = Path(os.environ.get("SNOWBALLCOST_DATASET_DIR", here / "dataset"))
    csv_path = ds_dir / f"lengths_{dataset}_tokens.csv"
    if not csv_path.exists():
        return None
    try:
        df = pd.read_csv(csv_path, usecols=["answer_len"])
        vals = df["answer_len"].dropna().astype(int).to_numpy()
        if len(vals) == 0:
            return None
        p99 = float(np.percentile(vals, 99))
        vals = np.minimum(vals, int(round(p99)))
        return vals
    except Exception:
        return None


_NORMAL_LENGTH_RNG = np.random.default_rng()


def _sample_normal_length(dataset: str, fallback: int) -> int:
    """Per-request sample from the dataset's response-length population (P99-clipped).

    Returns `fallback` if the dataset CSV is missing or empty.
    """
    pop = _load_normal_length_population(dataset)
    if pop is None or len(pop) == 0:
        return int(fallback)
    return int(_NORMAL_LENGTH_RNG.choice(pop))


def _resolve_class_budget(user_class: str,
                          max_ctx: int,
                          prompt_tokens: int,
                          normal_output_target: int,
                          elephant_output_ratio: float,
                          elephant_output_target: Optional[int] = None,
                          safety: int = 256,
                          normal_output_mode: str = "fixed",
                          dataset: Optional[str] = None) -> Tuple[int, int]:
    """Return (min_tokens, max_tokens) for a given user_class.

    - normal (mode=fixed, default): min=32, max=min(normal_output_target, headroom).
    - normal (mode=p99_sample): per-request sample from dataset response_len population
      clipped at P99; max=min=sampled (EOS suppressed -> exact-length).
      Falls back to fixed cap if dataset CSV missing.
    - elephant: target = elephant_output_target if explicit else
                ratio x (max_ctx - prompt - safety). EOS-suppression path uses
                min == max so the model emits exactly `target` tokens.
    """
    full_budget = max(16, max_ctx - prompt_tokens - safety)

    if user_class == "normal":
        if normal_output_mode == "p99_sample" and dataset:
            sampled = _sample_normal_length(dataset, fallback=normal_output_target)
            tgt = max(32, min(sampled, full_budget))
            # EOS-suppressed exact-length: min == max
            return tgt, tgt
        return 32, max(32, min(int(normal_output_target), full_budget))

    if user_class == "stress_elephant":
        if elephant_output_target is not None:
            tgt = int(elephant_output_target)
        else:
            tgt = int(round(full_budget * float(elephant_output_ratio)))
        tgt = min(tgt, full_budget)
        tgt = max(tgt, 16)
        return tgt, tgt

    # Unknown class falls back to the elephant headroom for safety.
    return full_budget, full_budget


def _build_gen_args(engine: str,
                    user_class: str,
                    model_class: str,
                    output_control_method: str,
                    min_tokens: int,
                    max_tokens: int,
                    end_of_think_text: Optional[str] = None,
                    final_answer_budget: int = 1024) -> Dict[str, Any]:
    """Build sampling/generation kwargs for a single-call (non two-phase) request.

    Two-phase reasoning elephants are handled separately in `_do_one_request`,
    which builds phase-1 and phase-2 args directly. This function still owns
    the single-call paths: normal, elephant-on-chat-model, and elephant-with
    max_tokens-only or natural sampling.
    """
    base: Dict[str, Any] = dict(temperature=0.0, stream=True, stop=None)
    base["max_tokens"] = max_tokens

    if output_control_method == "natural":
        # No min_tokens / no ignore_eos: model decides when to stop.
        base["temperature"] = 0.7
        return base

    if output_control_method == "max_tokens":
        # Cap only; do not suppress EOS.
        return base

    # eos_suppression path. Chat models: ignore EOS so output runs to max_tokens.
    base["ignore_eos"] = True
    base["min_tokens"] = min_tokens
    return base


def _build_reasoning_phase_args(max_tokens_total: int,
                                final_answer_budget: int,
                                end_of_think_text: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Construct phase-1 and phase-2 sampling kwargs for reasoning two-phase.

    Phase 1: long thinking with `</think>` banned so the thinking segment fills
    its budget. `min_tokens == max_tokens` so length is exact.
    Phase 2: continues from the phase-1 text + `</think>` prefix with normal
    sampling; capped at `final_answer_budget` tokens.
    """
    thinking_budget = max(16, int(max_tokens_total) - int(final_answer_budget))
    p1: Dict[str, Any] = {
        "temperature": 0.0,
        "stream": True,
        "stop": None,
        "ignore_eos": True,
        "min_tokens": thinking_budget,
        "max_tokens": thinking_budget,
        # vLLM OpenAI-compat extension: ban substring at decode time.
        "bad_words": [end_of_think_text],
    }
    p2: Dict[str, Any] = {
        "temperature": 0.7,
        "stream": True,
        "stop": None,
        "max_tokens": int(final_answer_budget),
    }
    return p1, p2


# ---------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------

async def _do_one_request(*, engine: str, client: OpenAICompatClient,
                          rec: Dict[str, Any], user_class: str,
                          model_class: str,
                          output_control_method: str,
                          min_tokens: int, max_tokens: int,
                          arrival_process: str, arrival_time: float,
                          out_path: str, count_tokens, model_key: str,
                          hardware_id: Optional[str],
                          early_exit_max_tokens: Optional[int],
                          end_of_think_text: Optional[str] = None,
                          final_answer_budget: int = 1024,
                          chat_template_fn=None,
                          extra_metadata: Optional[Dict[str, Any]] = None,
                          extra_body: Optional[Dict[str, Any]] = None) -> None:
    req_id = str(uuid.uuid4())
    is_elephant = user_class in ("knee_crossing", "stress_elephant", "realistic_long_output")

    # Reasoning two-phase routing: only when *all three* conditions hold.
    use_two_phase = (
        model_class == "reasoning"
        and user_class == "stress_elephant"
        and output_control_method == "eos_suppression"
        and bool(end_of_think_text)
    )

    if use_two_phase:
        p1_args, p2_args = _build_reasoning_phase_args(
            max_tokens_total=max_tokens,
            final_answer_budget=final_answer_budget,
            end_of_think_text=end_of_think_text,
        )
        if extra_body:
            p1_args.update(extra_body)
            p2_args.update(extra_body)
        p1_args["_rid"] = req_id
        p2_args["_rid"] = req_id
        templated_user_prompt = None
        if chat_template_fn is not None:
            try:
                templated_user_prompt = chat_template_fn(rec["prompt_text"])
            except Exception:
                templated_user_prompt = None
        timing = await client.generate_with_timing_two_phase(
            rec["prompt_text"], p1_args, p2_args,
            end_of_think_text=end_of_think_text,
            early_exit_max_tokens=early_exit_max_tokens,
            templated_user_prompt=templated_user_prompt,
        )
        suppression_target = "end_of_think"
        sampling_params_recorded = {
            "phase1": {k: v for k, v in p1_args.items() if not k.startswith("_")},
            "phase2": {k: v for k, v in p2_args.items() if not k.startswith("_")},
        }
    else:
        gen_args = _build_gen_args(
            engine, user_class, model_class, output_control_method,
            min_tokens, max_tokens,
            end_of_think_text=end_of_think_text,
            final_answer_budget=final_answer_budget,
        )
        if extra_body:
            gen_args.update(extra_body)
        gen_args["_rid"] = req_id
        timing = await client.generate_with_timing(
            rec["prompt_text"], gen_args,
            early_exit_max_tokens=early_exit_max_tokens,
        )
        if output_control_method == "eos_suppression":
            suppression_target = "eos"
        else:
            suppression_target = "none"
        sampling_params_recorded = {k: v for k, v in gen_args.items() if not k.startswith("_")}

    output_text = timing.get("output_text") or ""
    out_tok = int(count_tokens(output_text))
    decode_s = timing.get("decode_c") if timing.get("decode_c") else float("nan")
    tbt_s = (decode_s / out_tok) if (math.isfinite(decode_s) and out_tok > 0) else float("nan")

    record = RequestRecord(
        request_id=req_id,
        engine=engine,
        dataset=rec.get("dataset", "unknown"),
        source_row=rec.get("source_row"),
        prompt_sha256=rec.get("prompt_sha256"),
        is_elephant=is_elephant,
        model=model_key,
        prompt_len_tokens=int(rec.get("prompt_len", 0) or 0),
        output_len_tokens=out_tok,
        observed_output_tokens=out_tok,
        target_output_tokens=max_tokens,
        max_output_tokens=max_tokens,
        ttft_c=timing.get("ttft_c"),
        ttft_s=timing.get("ttft_c"),
        decode_c=timing.get("decode_c"),
        e2e_c=timing.get("e2e_c"),
        tbt_s=tbt_s,
        early_exit=timing.get("early_exit"),
        arrival_time=arrival_time,
        arrival_process=arrival_process,
        user_class=user_class,
        output_control_method=output_control_method,
        hardware_id=hardware_id,
        sampling_params=sampling_params_recorded,
        metadata=extra_metadata,
        # Two-phase reasoning fields. Single-call paths leave them None.
        model_class=model_class,
        suppression_target=suppression_target,
        thinking_tokens=timing.get("thinking_tokens"),
        final_answer_tokens=timing.get("final_answer_tokens"),
        phase1_decode_s=timing.get("phase1_decode_s"),
        phase2_decode_s=timing.get("phase2_decode_s"),
        phase1_e2e_s=timing.get("phase1_e2e_s"),
        phase2_e2e_s=timing.get("phase2_e2e_s"),
    )
    with open(out_path, "a", encoding="utf-8") as f:
        f.write(record.to_ndjson_row() + "\n")


def _append_error_row(out_path: str, engine: str, rec: dict, user_class: str,
                      output_control_method, arrival_time, arrival_process,
                      model_key: str, hardware_id, model_class,
                      exc: BaseException) -> None:
    """Record a request that failed at the transport/admission level as an
    ndjson row (no ttft/e2e, metadata.error set) instead of crashing the run.

    At high Poisson rates several hundred concurrent SSE streams can starve
    the server's accept loop so that new connections fail. A request the
    server cannot even accept is data (it was never admitted), not a client
    bug, so it is logged rather than aborting the whole run.
    """
    import uuid as _uuid
    record = RequestRecord(
        request_id="err-" + _uuid.uuid4().hex[:12],
        engine=engine,
        dataset=rec.get("dataset", "unknown"),
        is_elephant=(user_class == "stress_elephant"),
        model=model_key,
        prompt_len_tokens=int(rec.get("prompt_len", 0) or 0),
        output_len_tokens=0,
        observed_output_tokens=0,
        arrival_time=arrival_time,
        arrival_process=arrival_process,
        user_class=user_class,
        output_control_method=output_control_method,
        hardware_id=hardware_id,
        model_class=model_class,
        metadata={"request_failed": True,
                  "error": f"{type(exc).__name__}: {str(exc)[:300]}"},
    )
    with open(out_path, "a", encoding="utf-8") as f:
        f.write(record.to_ndjson_row() + "\n")


# ---------------------------------------------------------------------------
# Prompt sources: legacy single dataset vs workload-mix
# ---------------------------------------------------------------------------

class _LegacyPromptSource:
    """Sample N prompts up front from one CSV; pre-decide elephant flags."""

    def __init__(self, csv_path: str, n: int, seed: int, p_elephant: float):
        df = load_prompts(csv_path)
        self.prompts = sample_prompts(df, n, seed)
        rng_state = (seed * 1315423911) & 0xFFFFFFFF
        self.is_elephant = []
        for i in range(len(self.prompts)):
            rng_state = (1103515245 * rng_state + 12345) & 0x7fffffff
            self.is_elephant.append((rng_state / 0x7fffffff) < p_elephant)

    def get(self, i: int) -> Tuple[Dict[str, Any], str]:
        # Poisson can emit more arrivals than len(self.prompts); cycle the pre-sampled
        # pool (preserves the elephant fraction) instead of IndexError-ing.
        n = len(self.prompts)
        rec = self.prompts[i % n]
        cls = "stress_elephant" if self.is_elephant[i % n] else "normal"
        return rec, cls


class _MixedPromptSource:
    """Weighted mix of multiple CSVs with explicit per-entry user_class."""

    def __init__(self, mix: List[Dict[str, Any]], seed: int):
        import numpy as np
        self.rng = np.random.default_rng(seed)
        csv_map = _load_datasets_csv_map()
        self.entries = []  # list of (df, weight, user_class, dataset_name)
        for m in mix:
            ds = m["dataset"]
            csv = m.get("lengths_csv") or csv_map.get(ds)
            if not csv:
                raise ValueError(f"workload-mix dataset '{ds}' has no CSV in datasets.yaml")
            df = load_prompts(csv)
            self.entries.append((df, float(m["weight"]), m.get("user_class", "normal"), ds))
        self.weights = [e[1] for e in self.entries]

    def get(self, i: int) -> Tuple[Dict[str, Any], str]:
        idx = int(self.rng.choice(len(self.entries), p=self.weights))
        df, _w, cls, ds = self.entries[idx]
        row = df.sample(n=1, random_state=int(self.rng.integers(0, 2**31 - 1))).iloc[0]
        src = row.get("source_row")
        rec = {
            "dataset": ds,
            "prompt_text": str(row["prompt_text"]),
            "prompt_len": int(row.get("prompt_len", 0) or 0),
            "source_row": int(src) if src is not None and pd.notna(src) else None,
            "prompt_sha256": hashlib.sha256(str(row["prompt_text"]).encode("utf-8")).hexdigest(),
        }
        # Legacy mix entries knee_crossing / realistic_long_output map to
        # stress_elephant.
        if cls in ("knee_crossing", "realistic_long_output"):
            cls = "stress_elephant"
        return rec, cls


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

async def main() -> None:
    ap = argparse.ArgumentParser()
    # ---- core options ---------------------------------------------------------
    ap.add_argument("--engine", required=True, choices=["vllm", "sglang"])
    ap.add_argument("--endpoint", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--dataset", default=None,
                    help="Required unless --workload-mix is set.")
    ap.add_argument("--lengths_csv", default=None,
                    help="Required unless --workload-mix is set.")
    ap.add_argument("--use_chat", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--num_requests", type=int, default=512)
    ap.add_argument("--p_elephant", type=float, default=0.0)
    ap.add_argument("--elephant_output_ratio", type=float, default=1.0,
                    help="Fraction of headroom (max_ctx - prompt - safety) used for the elephant budget. "
                         "1.0 = fill the entire remaining context. Used when --elephant-output-target is unset.")
    ap.add_argument("--seed", type=int, default=2025)
    ap.add_argument("--max_ctx", type=int, default=None,
                    help="Per-model max context. Drives the elephant headroom calculation.")
    ap.add_argument("--metrics_url", type=str, default=None)
    ap.add_argument("--metrics_interval", type=float, default=0.1)
    ap.add_argument("--early_exit", action="store_true", default=False)
    ap.add_argument("--early_exit_max_tokens", type=int, default=5000)
    ap.add_argument("--out_dir", type=str, default="./out/runs")

    # ---- arrival process, workload mix, output control -----------------------
    ap.add_argument("--arrival-process", dest="arrival_process",
                    default="burst", choices=["burst", "closed_loop", "poisson"])
    ap.add_argument("--rate-rps", dest="rate_rps", type=float, default=None,
                    help="Poisson arrival rate (requests/sec).")
    ap.add_argument("--duration-s", dest="duration_s", type=float, default=None,
                    help="Poisson duration in seconds.")
    ap.add_argument("--workload-mix", dest="workload_mix", type=str, default=None,
                    help="JSON list: [{dataset, weight, user_class}, ...]")
    ap.add_argument("--output-control-method", dest="output_control_method",
                    default=None, choices=["natural", "max_tokens", "eos_suppression"],
                    help="Override per-request output control. If unset, derive from user_class.")
    ap.add_argument("--hardware-id", dest="hardware_id", default=None,
                    help="Free-form hardware label stored in each record, e.g. a800_8x.")
    ap.add_argument("--extra-body", dest="extra_body", default=None,
                    help="JSON object merged into every request body, e.g. "
                         "'{\"repetition_penalty\": 1.0}'.")

    # ---- elephant / normal length control and reasoning two-phase ------------
    ap.add_argument("--model-class", dest="model_class",
                    default="chat", choices=["chat", "reasoning"],
                    help="Routes elephant requests: chat -> single-call EOS suppression; "
                         "reasoning -> two-phase generation (ban </think> in phase 1, "
                         "normal final answer in phase 2).")
    ap.add_argument("--end-of-think-token", dest="end_of_think_token",
                    default="</think>",
                    help="Substring banned in phase-1 for reasoning elephants. "
                         "Also used as the bridge between phase 1 and phase 2.")
    ap.add_argument("--reasoning-final-answer-budget", dest="reasoning_final_answer_budget",
                    type=int, default=1024,
                    help="Max tokens for the phase-2 final answer when --model-class=reasoning. "
                         "Treated as the upper bound; phase 2 uses natural sampling so the "
                         "answer typically ends with EOS before this cap.")
    ap.add_argument("--normal-output-target", dest="normal_output_target",
                    type=int, default=512,
                    help="Max tokens cap for normal-class users when --normal-output-mode=fixed. "
                         "Ignored when --normal-output-mode=p99_sample.")
    ap.add_argument("--normal-output-mode", dest="normal_output_mode",
                    choices=["fixed", "p99_sample"], default="fixed",
                    help="How to set normal user output budget: "
                         "'fixed' = use --normal-output-target as max cap (legacy); "
                         "'p99_sample' = per-request sample from "
                         "dataset/lengths_<dataset>_tokens.csv answer_len column (clipped at "
                         "P99), EOS-suppressed exact-length.")
    ap.add_argument("--elephant-output-target", dest="elephant_output_target",
                    type=int, default=None,
                    help="Explicit elephant target in tokens. When set, overrides "
                         "--elephant_output_ratio. Capped at (max_ctx - prompt - safety).")
    ap.add_argument("--tokenizer-path", dest="tokenizer_path", default=None,
                    help="Local tokenizer path (HF snapshot dir or repo). Defaults to "
                         "--model. Used for token counting AND, for reasoning two-phase, "
                         "to apply the chat template client-side so phase-2 can bypass "
                         "server-side template stripping via /v1/completions.")
    args = ap.parse_args()

    if "Yi" in args.model or "yi" in args.model.lower():
        args.use_chat = False

    # Mode validation
    mix = _parse_workload_mix(args.workload_mix)
    if mix is None and (not args.dataset or not args.lengths_csv):
        ap.error("either --workload-mix or both --dataset/--lengths_csv must be provided")

    ensure_dir(args.out_dir)
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    ee_suffix = f"_ee{args.early_exit_max_tokens}" if args.early_exit else ""
    model_key = (args.model.split("models--")[-1].split("/")[0]
                 if "models--" in args.model else args.model.strip("/").split("/")[-1])
    run_tag_parts = [
        args.dataset or "mix",
        args.engine,
        model_key,
        f"a-{args.arrival_process}",
    ]
    if args.arrival_process == "poisson":
        run_tag_parts.append(f"r{args.rate_rps:.2f}_d{int(args.duration_s or 0)}")
    else:
        run_tag_parts.append(f"n{args.num_requests}")
    if mix is None:
        if args.elephant_output_target is not None:
            tag = f"p{args.p_elephant:.3f}_t{args.elephant_output_target}"
        else:
            tag = f"p{args.p_elephant:.3f}_l{args.elephant_output_ratio:.3f}"
        run_tag_parts.append(tag)
        run_tag_parts.append(f"no{args.normal_output_target}")
    run_tag_parts.append(ee_suffix.lstrip("_") or "")
    run_tag_parts.append(ts)
    run_tag = "_".join(p for p in run_tag_parts if p)
    out_path = os.path.join(args.out_dir, f"requests_{run_tag}.ndjson")
    kv_path = os.path.join(args.out_dir, f"kv_{run_tag}.csv") if args.metrics_url else None

    max_ctx = args.max_ctx or 8192
    hardware_id = args.hardware_id or "unknown"
    extra_body = json.loads(args.extra_body) if args.extra_body else None
    if extra_body is not None and not isinstance(extra_body, dict):
        ap.error("--extra-body must be a JSON object")

    client = OpenAICompatClient(base_url=args.endpoint, model=args.model, use_chat=args.use_chat)

    # Tokenizer for output-length counting + (reasoning) chat-template application.
    tok = None
    try:
        tok_src = args.tokenizer_path or args.model
        tok = AutoTokenizer.from_pretrained(tok_src, use_fast=True)

        def count_tokens(text: str) -> int:
            return len(tok.encode(text, add_special_tokens=False))
    except Exception:
        def count_tokens(text: str) -> int:
            return max(1, math.ceil(len(text) / 4))

    chat_template_fn = None
    if tok is not None and args.model_class == "reasoning":
        def chat_template_fn(user_text: str) -> str:
            return tok.apply_chat_template(
                [{"role": "user", "content": user_text}],
                tokenize=False, add_generation_prompt=True,
            )

    # KV cache poller
    stop_evt = asyncio.Event()
    metrics_task = None
    if args.metrics_url:
        metrics_task = asyncio.create_task(poll_metrics_to_csv(
            args.metrics_url, kv_path, args.metrics_interval, stop_evt, engine=args.engine))

    # Prompt source
    if mix is not None:
        source: Any = _MixedPromptSource(mix, args.seed)
    else:
        source = _LegacyPromptSource(args.lengths_csv, args.num_requests, args.seed, args.p_elephant)

    # Arrival schedule
    if args.arrival_process == "poisson":
        if args.rate_rps is None or args.duration_s is None:
            ap.error("--arrival-process poisson requires --rate-rps and --duration-s")
        sched_iter = make_schedule("poisson", rate_rps=args.rate_rps,
                                   duration_s=args.duration_s, seed=args.seed,
                                   max_requests=args.num_requests)
    else:
        sched_iter = make_schedule(args.arrival_process, n=args.num_requests)

    sem = asyncio.Semaphore(args.concurrency)

    async def _consume() -> None:
        tasks: List[asyncio.Task] = []
        i = 0
        async for idx, arrival_t in sched_iter:
            rec, user_class = source.get(i if mix else idx)
            i += 1
            method = args.output_control_method
            prompt_tokens = int(rec.get("prompt_len", 0) or 0)

            if method is None:
                # Default: elephant -> eos_suppression; normal -> natural.
                method = "eos_suppression" if user_class == "stress_elephant" else "natural"

            min_t, max_t = _resolve_class_budget(
                user_class,
                max_ctx=max_ctx,
                prompt_tokens=prompt_tokens,
                normal_output_target=args.normal_output_target,
                elephant_output_ratio=args.elephant_output_ratio,
                elephant_output_target=args.elephant_output_target,
                normal_output_mode=args.normal_output_mode,
                dataset=args.dataset,
            )

            async def _runner(rec=rec, user_class=user_class, method=method,
                              min_t=min_t, max_t=max_t, arrival_t=arrival_t):
                async with sem:
                    early_exit_tokens = args.early_exit_max_tokens if args.early_exit else None
                    try:
                        await _do_one_request(
                            engine=args.engine, client=client, rec=rec,
                            user_class=user_class, model_class=args.model_class,
                            output_control_method=method,
                            min_tokens=min_t, max_tokens=max_t,
                            arrival_process=args.arrival_process,
                            arrival_time=arrival_t, out_path=out_path,
                            count_tokens=count_tokens, model_key=model_key,
                            hardware_id=hardware_id,
                            early_exit_max_tokens=early_exit_tokens,
                            end_of_think_text=args.end_of_think_token,
                            final_answer_budget=args.reasoning_final_answer_budget,
                            chat_template_fn=chat_template_fn,
                            extra_body=extra_body,
                        )
                    except Exception as e:
                        # Transport/admission failure is data, not a crash;
                        # see _append_error_row.
                        try:
                            _append_error_row(
                                out_path, args.engine, rec, user_class, method,
                                arrival_t, args.arrival_process, model_key,
                                hardware_id, args.model_class, e)
                        except Exception:
                            pass

            tasks.append(asyncio.create_task(_runner()))

        # Wait for all tasks to finish (Poisson keeps spawning while time remains).
        if tasks:
            for fut in tqdm(asyncio.as_completed(tasks), total=len(tasks), desc="Requests"):
                await fut

    await _consume()

    if metrics_task:
        stop_evt.set()
        await metrics_task

    print(f"[OK] Wrote per-request NDJSON to: {out_path}")
    if kv_path:
        print(f"[OK] Wrote KV-cache timeseries to: {kv_path}")


if __name__ == "__main__":
    try:
        import uvloop  # type: ignore

        uvloop.install()
    except Exception:
        pass
    asyncio.run(main())
