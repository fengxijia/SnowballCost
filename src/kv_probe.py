# -*- coding: utf-8 -*-
"""
kv_probe.py
-----------
Poll /metrics endpoint (Prometheus format) for vLLM / SGLang and write
time-series CSV with **unified column names** (no engine prefix).

Uses prometheus_client.parser for robust parsing instead of regex.
"""
from __future__ import annotations
import asyncio, time, csv, math
from typing import Optional
import httpx
from prometheus_client.parser import text_string_to_metric_families

# ===================================================================
# Engine-specific Prometheus metric name -> unified column name
# ===================================================================
# Gauges: instantaneous values
GAUGE_MAP: dict[str, dict[str, str]] = {
    "vllm": {
        "num_requests_running":  "vllm:num_requests_running",
        "num_requests_waiting":  "vllm:num_requests_waiting",
        "num_requests_swapped":  "vllm:num_requests_swapped",
        "kv_cache_usage":        "vllm:kv_cache_usage_perc",
    },
    "sglang": {
        "num_requests_running":  "sglang:num_running_reqs",
        "num_requests_waiting":  "sglang:num_queue_reqs",
        "kv_cache_usage":        "sglang:token_usage",
        "num_used_tokens":       "sglang:num_used_tokens",
        "cache_hit_rate":        "sglang:cache_hit_rate",
        "gen_throughput":        "sglang:gen_throughput",
        "avg_queue_latency":     "sglang:avg_request_queue_latency",
        "total_retracted_reqs":  "sglang:total_retracted_reqs",
    },
}

# Counters: monotonically increasing values (delta computed downstream)
COUNTER_MAP: dict[str, dict[str, str]] = {
    "vllm": {
        "prompt_tokens_total":       "vllm:prompt_tokens_total",
        "generation_tokens_total":   "vllm:generation_tokens_total",
        "request_success_total":     "vllm:request_success_total",
        "prefix_cache_hit_tokens":   "vllm:prefix_cache_hit_tokens_total",
        "prefix_cache_miss_tokens":  "vllm:prefix_cache_miss_tokens_total",
        "num_preemptions_total":     "vllm:num_preemptions_total",
    },
    "sglang": {
        # SGLang may not expose cumulative token counters; gen_throughput is
        # in GAUGE_MAP above. Add any counters here when available.
    },
}

# ===================================================================
# Merged column order for CSV header (union of all unified keys)
# ===================================================================
ALL_UNIFIED_KEYS = [
    # Gauges
    "num_requests_running",
    "num_requests_waiting",
    "num_requests_swapped",
    "kv_cache_usage",
    "num_used_tokens",
    "cache_hit_rate",
    "gen_throughput",
    "avg_queue_latency",
    "total_retracted_reqs",
    # Counters
    "prompt_tokens_total",
    "generation_tokens_total",
    "request_success_total",
    "prefix_cache_hit_tokens",
    "prefix_cache_miss_tokens",
    "num_preemptions_total",
]


def _get_metric_maps(engine: str):
    """Return (unified_key -> prometheus_name) mapping for the given engine."""
    gauges = GAUGE_MAP.get(engine, {})
    counters = COUNTER_MAP.get(engine, {})
    # Combine: unified_key -> prometheus_metric_name
    combined = {}
    combined.update(gauges)
    combined.update(counters)
    return combined


def _parse_metrics_text(text: str, engine: str) -> dict[str, float]:
    """Parse Prometheus text -> {unified_key: value}."""
    # Build reverse map: prometheus_name -> unified_key
    forward = _get_metric_maps(engine)
    reverse: dict[str, str] = {v: k for k, v in forward.items()}

    vals: dict[str, float] = {k: float("nan") for k in ALL_UNIFIED_KEYS}

    for family in text_string_to_metric_families(text):
        prom_name = family.name
        # Prometheus metric names use _ but vLLM/SGLang use : separator.
        # prometheus_client.parser normalizes : to _ in some versions,
        # so we try both the raw name and with : replaced.
        candidates = [prom_name]
        if "_" in prom_name:
            # Try restoring : separator (vllm_xxx -> vllm:xxx, sglang_xxx -> sglang:xxx)
            for prefix in ("vllm", "sglang"):
                if prom_name.startswith(prefix + "_"):
                    candidates.append(prefix + ":" + prom_name[len(prefix) + 1:])

        # prometheus_client's parser drops the "_total" suffix from counter
        # family names (vllm:num_preemptions_total is reported as
        # vllm:num_preemptions), so every counter above silently stayed NaN.
        # Try both spellings and stay correct across parser versions.
        for cand in list(candidates):
            if cand.endswith("_total"):
                candidates.append(cand[: -len("_total")])
            else:
                candidates.append(cand + "_total")

        unified_key = None
        for cand in candidates:
            if cand in reverse:
                unified_key = reverse[cand]
                break

        if unified_key is None:
            continue

        # Take the first sample value (most metrics have exactly one sample)
        for sample in family.samples:
            vals[unified_key] = sample.value
            break

    return vals


# ===================================================================
# Main polling function
# ===================================================================

async def poll_metrics_to_csv(
    metrics_url: str,
    csv_path: str,
    interval_s: float = 0.1,
    stop_event: Optional[asyncio.Event] = None,
    engine: str = "vllm",
) -> None:
    """
    Poll /metrics at `interval_s` and write time-series CSV.

    CSV columns: t, <ALL_UNIFIED_KEYS...>
    Only columns relevant to the engine will have real values; others are NaN.
    """
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["t", *ALL_UNIFIED_KEYS])

        async with httpx.AsyncClient(timeout=5.0) as client:
            while True:
                now = time.perf_counter()
                vals = {k: float("nan") for k in ALL_UNIFIED_KEYS}

                try:
                    r = await client.get(metrics_url)
                    vals = _parse_metrics_text(r.text, engine)
                except Exception:
                    pass  # keep NaN row

                writer.writerow([now, *[vals[k] for k in ALL_UNIFIED_KEYS]])
                f.flush()

                if stop_event and stop_event.is_set():
                    return

                await asyncio.sleep(interval_s)


# ===================================================================
# KVCapture context manager (peak tracker)
# ===================================================================

class KVCapture:
    """Context manager that captures peak system metrics during a benchmark run."""

    def __init__(self, metrics_url: str, interval_s: float = 0.05, engine: str = "vllm"):
        self.metrics_url = metrics_url
        self.interval_s = interval_s
        self.engine = engine
        self._stop_event = asyncio.Event()
        self._task = None

        self.peak_kv_usage = 0.0
        self.peak_running = 0
        self.peak_waiting = 0
        self.peak_gen_throughput = 0.0
        self.peak_queue_latency = 0.0

    async def _poll(self):
        async with httpx.AsyncClient(timeout=2.0) as client:
            while not self._stop_event.is_set():
                try:
                    r = await client.get(self.metrics_url)
                    vals = _parse_metrics_text(r.text, self.engine)

                    v = vals.get("kv_cache_usage", 0.0)
                    if v == v:  # not NaN
                        self.peak_kv_usage = max(self.peak_kv_usage, v)

                    v = vals.get("num_requests_running", 0.0)
                    if v == v:
                        self.peak_running = max(self.peak_running, int(v))

                    v = vals.get("num_requests_waiting", 0.0)
                    if v == v:
                        self.peak_waiting = max(self.peak_waiting, int(v))

                    v = vals.get("gen_throughput", 0.0)
                    if v == v:
                        self.peak_gen_throughput = max(self.peak_gen_throughput, v)

                    v = vals.get("avg_queue_latency", 0.0)
                    if v == v:
                        self.peak_queue_latency = max(self.peak_queue_latency, v)

                except Exception:
                    pass

                await asyncio.sleep(self.interval_s)

    async def __aenter__(self):
        self._task = asyncio.create_task(self._poll())
        return self

    async def __aexit__(self, exc_type, exc, tb):
        self._stop_event.set()
        if self._task:
            await self._task

    def summary(self) -> dict:
        return {
            "peak_kv_usage": f"{self.peak_kv_usage:.2%}",
            "peak_running_reqs": self.peak_running,
            "peak_waiting_reqs": self.peak_waiting,
            "peak_gen_throughput_tps": f"{self.peak_gen_throughput:.2f}",
            "peak_queue_latency_s": f"{self.peak_queue_latency:.3f}",
        }
