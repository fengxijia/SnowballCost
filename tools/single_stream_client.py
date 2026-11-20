# -*- coding: utf-8 -*-
"""Single-stream ultra-long decode probe.

Sends one request at a time to an OpenAI-compatible endpoint (vLLM or SGLang) at a
list of output lengths, with EOS suppressed (ignore_eos, min_tokens == max_tokens),
and times the decode. This is the client behind the 128K to 1M sweeps and the
penalty-off ladders used to fit the decode-time model.

Token accounting: an SSE chunk may carry more than one token and engines chunk
differently, so the number of chunks is not a token count. The client requests
stream_options.include_usage and uses usage.completion_tokens as the decoded-token
count; tpot_s is decode time per token. finish_reason and ok_exact_length make a run
that stopped short of the target visible.

Repetition penalty: Qwen2.5 checkpoints ship a generation_config with
repetition_penalty 1.05, which vLLM applies by default and SGLang does not. Pass
--repetition-penalty 1.0 (or set the environment variable REP_PEN=1.0) to send the
same sampler to both engines.

Usage:
  python tools/single_stream_client.py --endpoint http://localhost:8000 \
      --engine vllm --model Qwen/Qwen2.5-7B-Instruct-1M --out sweep.json \
      --lengths 131072,262144,524288,786432,1000000 --repetition-penalty 1.0 \
      --tag penalty_off
"""
import argparse
import json
import os
import sys
import time

import httpx

DEFAULT_PROMPT = "Write an extremely long, detailed technical essay."


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--endpoint", required=True, help="Server base URL, e.g. http://localhost:8000")
    ap.add_argument("--engine", required=True, help="Label written into each record (vllm, sglang, ...)")
    ap.add_argument("--model", required=True, help="Served model name")
    ap.add_argument("--out", required=True, help="Output JSON (list of records, rewritten after every point)")
    ap.add_argument("--tag", default="", help="Free-form config label written into each record")
    ap.add_argument("--lengths", default=os.environ.get("LENGTHS", "131072,524288,1000000"),
                    help="Comma-separated output lengths in tokens")
    ap.add_argument("--prompt", default=DEFAULT_PROMPT, help="Single user turn sent with every request")
    ap.add_argument("--repetition-penalty", type=float,
                    default=float(os.environ["REP_PEN"]) if os.environ.get("REP_PEN") else None,
                    help="If set, sent as repetition_penalty in every request body")
    ap.add_argument("--extra-body", default=None,
                    help="JSON object merged into every request body")
    return ap.parse_args(argv)


def run_point(endpoint, model, L, prompt, extra):
    payload = {"model": model, "messages": [{"role": "user", "content": prompt}],
               "stream": True, "max_tokens": L, "min_tokens": L,
               "ignore_eos": True, "temperature": 0.0,
               "stream_options": {"include_usage": True}}
    payload.update(extra)
    t0 = time.perf_counter(); ttft = None; n_chunks = 0
    completion_tokens = None; finish_reason = None; err = None
    try:
        with httpx.stream("POST", f"{endpoint.rstrip('/')}/v1/chat/completions",
                          json=payload, timeout=None) as r:
            if r.status_code != 200:
                err = f"HTTP {r.status_code}: {r.read()[:200]!r}"
            else:
                for line in r.iter_lines():
                    if not line or not line.startswith("data:"):
                        continue
                    d = line[5:].strip()
                    if d == "[DONE]":
                        break
                    try:
                        ev = json.loads(d)
                    except Exception:
                        continue
                    ch = ev.get("choices") or []
                    if ch:
                        c0 = ch[0]
                        tok = (c0.get("delta") or {}).get("content") or c0.get("text") or ""
                        if c0.get("finish_reason"):
                            finish_reason = c0["finish_reason"]
                        if tok:
                            if ttft is None:
                                ttft = time.perf_counter() - t0
                            n_chunks += 1
                    if ev.get("usage"):
                        completion_tokens = ev["usage"].get("completion_tokens", completion_tokens)
    except Exception as e:
        err = f"{type(e).__name__}: {e}"
    total = time.perf_counter() - t0
    decode = total - (ttft or 0.0)
    ntok = completion_tokens if completion_tokens is not None else n_chunks
    return dict(completion_tokens=completion_tokens, n_chunks=n_chunks,
                finish_reason=finish_reason, ok_exact_length=(completion_tokens == L),
                ttft_s=ttft, decode_s=decode, tpot_s=decode / max(1, ntok - 1),
                decode_tok_per_s=(ntok - 1) / decode if decode > 0 else None, error=err)


def main(argv=None):
    a = parse_args(argv)
    lengths = [int(x) for x in a.lengths.split(",") if x.strip()]
    extra = json.loads(a.extra_body) if a.extra_body else {}
    if a.repetition_penalty is not None:
        extra["repetition_penalty"] = a.repetition_penalty
    results = []
    for L in lengths:
        rec = {"engine": a.engine, "config": a.tag, "target": L,
               "repetition_penalty": extra.get("repetition_penalty")}
        rec.update(run_point(a.endpoint, a.model, L, a.prompt, extra))
        results.append(rec)
        print(f"[single-stream] {a.engine}/{a.tag} L={L} tok={rec['completion_tokens']} "
              f"finish={rec['finish_reason']} exact={rec['ok_exact_length']} "
              f"decode={rec['decode_s']:.1f}s tpot={rec['tpot_s'] * 1000:.3f}ms"
              + (f" ERROR {rec['error']}" if rec["error"] else ""), flush=True)
        with open(a.out, "w") as f:  # incremental: survives a wall-time kill
            json.dump(results, f, indent=2)
    # exit non-zero if every point failed
    if results and all(r.get("error") for r in results):
        print("[single-stream] all points failed", flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
