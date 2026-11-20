# -*- coding: utf-8 -*-
"""
trace_schema.py
---------------
Unified per-request NDJSON schema written by ``client_loadgen.py``.
Legacy field names (ttft_c, decode_c, e2e_c, output_len_tokens) are kept
next to the newer ones so older analysis scripts keep working; defaults are
derived from the legacy fields when callers do not pass them.
DATA.md documents every field.

Usage:
    from src.trace_schema import RequestRecord, SessionRecord

    rec = RequestRecord(
        request_id=req_id,
        engine="vllm",
        dataset="lmsys_arena",
        is_elephant=True,
        prompt_len_tokens=128,
        observed_output_tokens=65536,
        ttft_s=14.6, decode_c=6057.3, e2e_c=6071.9, tbt_s=0.092,
    )
    f.write(rec.to_ndjson_row() + "\\n")
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field, fields
from typing import Any, Dict, Optional

OutputControlMethod = str  # "natural" | "max_tokens" | "eos_suppression"
ArrivalProcess = str       # "burst" | "closed_loop" | "poisson"
UserClass = str            # "normal" | "stress_elephant"
                           # Legacy classes "realistic_long_output" / "knee_crossing"
                           # are mapped to "stress_elephant".
SuppressionTarget = str    # "eos" | "end_of_think" | "none"
ModelClass = str           # "chat" | "reasoning"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _derive_user_class(is_elephant: Optional[bool], user_class: Optional[UserClass]) -> UserClass:
    if user_class:
        # Both legacy long-output classes collapse to "stress_elephant".
        if user_class in ("knee_crossing", "realistic_long_output"):
            return "stress_elephant"
        return user_class
    if is_elephant:
        return "stress_elephant"
    return "normal"


def _derive_output_control(is_elephant: Optional[bool],
                           output_control_method: Optional[OutputControlMethod]) -> OutputControlMethod:
    if output_control_method:
        return output_control_method
    # Legacy elephant path always used EOS suppression; normal path is
    # "natural" because no min_tokens is enforced.
    return "eos_suppression" if is_elephant else "natural"


def _coerce_finite(x: Any) -> Any:
    """JSON does not handle NaN / inf; coerce to None for downstream tools."""
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


# ---------------------------------------------------------------------------
# RequestRecord
# ---------------------------------------------------------------------------

@dataclass
class RequestRecord:
    """One request emitted by the load generator.

    Required fields are the absolute minimum so legacy callers do not need to
    populate every new field; all defaults are populated by ``to_ndjson_row``.
    """

    # --- identity -----------------------------------------------------------
    request_id: str
    engine: str
    dataset: str

    # --- legacy carryover (existing analysis scripts read these) -----------
    is_elephant: Optional[bool] = None
    model: Optional[str] = None
    prompt_len_tokens: int = 0
    output_len_tokens: Optional[int] = None
    ttft_c: Optional[float] = None
    decode_c: Optional[float] = None
    e2e_c: Optional[float] = None
    ttft_s: Optional[float] = None  # alias used by some legacy plots
    tbt_s: Optional[float] = None
    early_exit: Optional[bool] = None

    # --- extended schema ----------------------------------------------------
    session_id: Optional[str] = None
    turn_id: int = 0
    scenario: Optional[str] = None
    # Prompt text is never written; the prompt is identified by its row in
    # the source dataset (when the lengths CSV carries it) and by a hash.
    source_row: Optional[int] = None
    prompt_sha256: Optional[str] = None
    observed_output_tokens: Optional[int] = None
    target_output_tokens: Optional[int] = None
    max_output_tokens: Optional[int] = None
    output_control_method: Optional[OutputControlMethod] = None
    arrival_time: Optional[float] = None
    arrival_process: Optional[ArrivalProcess] = None
    user_class: Optional[UserClass] = None
    tokenizer: Optional[str] = None
    hardware_id: Optional[str] = None
    sampling_params: Optional[Dict[str, Any]] = None
    metadata: Optional[Dict[str, Any]] = None

    # --- reasoning two-phase fields --------------------------------------------
    # Populated by client_loadgen.py when a reasoning-model elephant request
    # is split into phase-1 (long thinking, </think> banned) and phase-2
    # (normal-length final answer).
    model_class: Optional[ModelClass] = None             # "chat" | "reasoning"
    suppression_target: Optional[SuppressionTarget] = None  # "eos" | "end_of_think" | "none"
    thinking_tokens: Optional[int] = None
    final_answer_tokens: Optional[int] = None
    phase1_decode_s: Optional[float] = None
    phase2_decode_s: Optional[float] = None
    phase1_e2e_s: Optional[float] = None
    phase2_e2e_s: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        """Materialize all fields with derived defaults. Both new and legacy
        keys are written so consumers from either generation work.
        """
        d: Dict[str, Any] = {f.name: getattr(self, f.name) for f in fields(self)}

        # Derived defaults.
        if d["session_id"] is None:
            d["session_id"] = d["request_id"]
        if d["arrival_process"] is None:
            d["arrival_process"] = "burst"
        d["user_class"] = _derive_user_class(d.get("is_elephant"), d.get("user_class"))
        d["output_control_method"] = _derive_output_control(
            d.get("is_elephant"), d.get("output_control_method"))

        if d["observed_output_tokens"] is None and d.get("output_len_tokens") is not None:
            d["observed_output_tokens"] = d["output_len_tokens"]
        if d["output_len_tokens"] is None and d.get("observed_output_tokens") is not None:
            d["output_len_tokens"] = d["observed_output_tokens"]

        if d["ttft_s"] is None and d.get("ttft_c") is not None:
            d["ttft_s"] = d["ttft_c"]
        if d["ttft_c"] is None and d.get("ttft_s") is not None:
            d["ttft_c"] = d["ttft_s"]

        # Sanitize floats so json.dumps does not emit NaN / Infinity.
        for k, v in list(d.items()):
            d[k] = _coerce_finite(v)
        return d

    def to_ndjson_row(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False)


# ---------------------------------------------------------------------------
# SessionRecord (multi-turn sessions; not used by the paper experiments)
# ---------------------------------------------------------------------------

@dataclass
class SessionRecord:
    session_id: str
    scenario: str
    dataset: str
    num_turns: int = 0
    total_input_tokens: int = 0
    total_prefill_tokens: int = 0
    total_decode_tokens: int = 0
    total_visible_output_tokens: int = 0
    total_reasoning_tokens: int = 0
    total_tool_call_tokens: int = 0
    total_tool_result_tokens: int = 0
    cumulative_context_tokens: int = 0
    prefix_cache_enabled: Optional[bool] = None
    metadata: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        for k, v in list(d.items()):
            d[k] = _coerce_finite(v)
        return d

    def to_ndjson_row(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False)


# ---------------------------------------------------------------------------
# Legacy-row -> RequestRecord adapter (used by validate_ndjson and analysis)
# ---------------------------------------------------------------------------

REQUEST_FIELDS = {f.name for f in fields(RequestRecord)}
SESSION_FIELDS = {f.name for f in fields(SessionRecord)}


def from_legacy_row(row: Dict[str, Any]) -> RequestRecord:
    """Best-effort coercion of an arbitrary NDJSON row (old or new) into a
    RequestRecord. Unknown keys land in ``metadata`` so we never lose data.
    """
    known = {k: v for k, v in row.items() if k in REQUEST_FIELDS}
    unknown = {k: v for k, v in row.items() if k not in REQUEST_FIELDS}
    if unknown:
        meta = known.get("metadata") or {}
        if not isinstance(meta, dict):
            meta = {"_meta": meta}
        meta.setdefault("legacy_extras", {}).update(unknown)
        known["metadata"] = meta
    # Required fields fallback.
    known.setdefault("request_id", row.get("request_id") or "unknown")
    known.setdefault("engine", row.get("engine") or "unknown")
    known.setdefault("dataset", row.get("dataset") or "unknown")
    return RequestRecord(**known)


__all__ = [
    "RequestRecord",
    "SessionRecord",
    "from_legacy_row",
    "REQUEST_FIELDS",
    "SESSION_FIELDS",
]
