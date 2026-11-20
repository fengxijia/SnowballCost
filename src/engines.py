# -*- coding: utf-8 -*-
"""
engines.py
----------
Thin OpenAI-compatible streaming client for both vLLM and SGLang HTTP servers.
Records submit/admit(first token)/finish timestamps.
"""
from __future__ import annotations
import asyncio, json, time
from typing import Optional, Dict, Any, AsyncIterator
import httpx

class Timing:
    def __init__(self):
        self.submit_time: float = time.perf_counter()
        self.admit_time: Optional[float] = None  # we define as time of first token
        self.finish_time: Optional[float] = None

    def as_dict(self) -> Dict[str, float]:
        return {
            "submit_time": self.submit_time,
            "admit_time": self.admit_time if self.admit_time is not None else float('nan'),
            "finish_time": self.finish_time if self.finish_time is not None else float('nan'),
            "ttft_c": (self.admit_time - self.submit_time) if self.admit_time else float('nan'),
            "decode_c": (self.finish_time - self.admit_time) if self.finish_time and self.admit_time else float('nan'),
            "e2e_c": (self.finish_time - self.submit_time) if self.finish_time else float('nan'),
        }

class OpenAICompatClient:
    """
    Works with /v1/chat/completions (preferred). For plain completions, set use_chat=False.
    We use SSE streaming ("data: {...}") to detect first token time.
    """
    def __init__(self, base_url: str, model: str, api_key: Optional[str] = None, use_chat: bool = True):
        self.base_url = base_url.rstrip('/')
        self.model = model
        self.api_key = api_key or "EMPTY"
        self.use_chat = use_chat

    def _endpoint(self) -> str:
        return f"{self.base_url}/v1/chat/completions" if self.use_chat else f"{self.base_url}/v1/completions"

    async def stream_generate(self, prompt: str, gen_args: Dict[str, Any],
                              messages_override: Optional[list] = None) -> AsyncIterator[Dict[str, Any]]:
        # Returns when the server sends [DONE].
        # messages_override: when set (two-phase reasoning), use these messages as-is.
        # Caller is responsible for setting `continue_final_message` / `add_generation_prompt`.
        headers = {"Authorization": f"Bearer {self.api_key}"}
        payload: Dict[str, Any] = {"model": self.model, "stream": True}

        if messages_override is not None:
            payload["messages"] = messages_override
            payload["user"] = gen_args.pop("_rid", None)
        elif self.use_chat:
            payload["messages"] = [{"role": "user", "content": prompt}]
            payload["user"] = gen_args.pop("_rid", None)  # request id passed in by the caller
        else:
            payload["prompt"] = prompt
            payload["user"] = gen_args.pop("_rid", None)  # request id passed in by the caller

        payload.update(gen_args or {})

        async with httpx.AsyncClient(timeout=None) as client:
            async with client.stream("POST", self._endpoint(), headers=headers, json=payload) as r:
                if r.status_code != 200:
                    body = await r.aread()
                    import logging
                    logging.warning("Server returned %d: %s", r.status_code, body[:500])
                    return
                async for line in r.aiter_lines():
                    if not line or not line.startswith("data:"):
                        continue
                    data = line[len("data:"):].strip()
                    if data == "[DONE]":
                        return
                    try:
                        yield json.loads(data)
                    except Exception:
                        # Some servers pack multiple events; attempt split
                        for chunk in data.split("\n\n"):
                            chunk = chunk.strip()
                            if not chunk or chunk == "[DONE]":
                                continue
                            try:
                                yield json.loads(chunk)
                            except Exception:
                                continue

    async def generate_with_timing(self, prompt: str, gen_args: Dict[str, Any],
                                    early_exit_max_tokens: int | None = None,
                                    messages_override: Optional[list] = None) -> Dict[str, Any]:
        # Per-request timing; Timing() records submit_time on construction.
        t = Timing()
        first_seen = False
        # Server-side response id, if the event carries one.
        out_id = None
        text_fragments = []
        token_count = 0
        usage = None  # server-reported token accounting (needs stream_options.include_usage)
        async for ev in self.stream_generate(prompt, gen_args, messages_override=messages_override):
            # Final chunk carries usage when stream_options={"include_usage": true}.
            # Re-tokenising output_text under-counts (detokenise->retokenise is lossy),
            # so the server's completion_tokens is the only trustworthy output length.
            if isinstance(ev, dict) and ev.get("usage"):
                usage = ev["usage"]
            # vLLM/SGLang both send choices deltas
            if not first_seen:
                t.admit_time = time.perf_counter()
                first_seen = True
                out_id = (
                (ev.get("id") if isinstance(ev, dict) else None)
                or (ev.get("response", {}).get("id") if isinstance(ev.get("response", {}), dict) else None)
            )
            choice = (ev.get("choices") or [{}])[0] if isinstance(ev.get("choices"), list) else {}
            delta = choice.get("delta") or {}
            # Some servers use "text" for non-chat
            token_txt = delta.get("content") or delta.get("reasoning_content") or choice.get("text") or ""
            if token_txt:
                text_fragments.append(token_txt)
                token_count += 1
            # early exit: abort stream when token count exceeds threshold
            if early_exit_max_tokens and token_count >= early_exit_max_tokens:
                break
        t.finish_time = time.perf_counter()
        output_text = "".join(text_fragments)
        out = t.as_dict()
        out["output_len_chars"] = len(output_text)
        out["output_text"] = output_text  # used by the caller for token counting; never written to logs
        out["server_resp_id"] = out_id  # may be None
        out["early_exit"] = (early_exit_max_tokens is not None and token_count >= early_exit_max_tokens)
        out["output_token_count_stream"] = token_count
        out["usage"] = usage
        out["completion_tokens"] = (usage or {}).get("completion_tokens")
        out["prompt_tokens"] = (usage or {}).get("prompt_tokens")
        return out

    async def generate_with_timing_two_phase(
        self,
        prompt: str,
        phase1_args: Dict[str, Any],
        phase2_args: Dict[str, Any],
        end_of_think_text: str = "</think>",
        early_exit_max_tokens: int | None = None,
        templated_user_prompt: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Two-phase generation for reasoning-model elephants.

        Phase 1: chat call with bad_words=["</think>"] so the thinking segment
        fills its budget without emitting the end-of-think token.

        Phase 2: prefers raw `/v1/completions` with `templated_user_prompt`
        prepended to phase-1's output + `</think>`. This bypasses server-side
        chat-template logic, which for some reasoning models (the DeepSeek reasoning
        family) strips the `<think>...</think>` segment from the assistant
        content before checking `continue_final_message`, breaking the call.
        When `templated_user_prompt` is None, falls back to the legacy
        chat-mode + `continue_final_message` path (kept for back-compat).
        """
        p1 = await self.generate_with_timing(prompt, dict(phase1_args),
                                              early_exit_max_tokens=early_exit_max_tokens)

        if templated_user_prompt is not None:
            bridge_text = (
                templated_user_prompt
                + (p1.get("output_text") or "")
                + end_of_think_text
                + "\n\n"
            )
            completion_client = OpenAICompatClient(
                base_url=self.base_url, model=self.model,
                api_key=self.api_key, use_chat=False,
            )
            p2_args = dict(phase2_args)
            p2 = await completion_client.generate_with_timing(
                bridge_text, p2_args,
                early_exit_max_tokens=None,
            )
        else:
            assistant_prefix = (p1.get("output_text") or "") + end_of_think_text
            messages = [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": assistant_prefix},
            ]
            p2_args = dict(phase2_args)
            p2_args.setdefault("add_generation_prompt", False)
            p2_args.setdefault("continue_final_message", True)
            p2 = await self.generate_with_timing(
                prompt, p2_args,
                early_exit_max_tokens=None,
                messages_override=messages,
            )

        def _f(x):
            return x if isinstance(x, (int, float)) and x == x else 0.0  # NaN-safe

        thinking_tokens = int(p1.get("output_token_count_stream") or 0)
        final_tokens = int(p2.get("output_token_count_stream") or 0)

        return {
            # User-perceived timing comes from phase 1; total decode/e2e adds both.
            "submit_time": p1.get("submit_time"),
            "admit_time": p1.get("admit_time"),
            "finish_time": p2.get("finish_time"),
            "ttft_c": p1.get("ttft_c"),
            "decode_c": _f(p1.get("decode_c")) + _f(p2.get("decode_c")),
            "e2e_c": _f(p1.get("e2e_c")) + _f(p2.get("e2e_c")),
            "output_text": (p1.get("output_text") or "") + end_of_think_text + (p2.get("output_text") or ""),
            "server_resp_id": p1.get("server_resp_id"),
            "early_exit": bool(p1.get("early_exit") or p2.get("early_exit")),
            "output_token_count_stream": thinking_tokens + final_tokens + 1,  # +1 for </think>
            # Two-phase specific fields:
            "thinking_tokens": thinking_tokens,
            "final_answer_tokens": final_tokens,
            "phase1_decode_s": p1.get("decode_c"),
            "phase2_decode_s": p2.get("decode_c"),
            "phase1_e2e_s": p1.get("e2e_c"),
            "phase2_e2e_s": p2.get("e2e_c"),
        }
