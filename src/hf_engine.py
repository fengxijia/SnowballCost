# -*- coding: utf-8 -*-
"""
hf_engine.py
------------
HuggingFace Transformers inference wrapper for single-user benchmarks.
Supports eager SDPA and FlashAttention-2 backends.
"""
from __future__ import annotations

import time
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    LogitsProcessor,
    LogitsProcessorList,
)


class FirstTokenTimer(LogitsProcessor):
    """Records wall-clock timestamp on the first call (after prefill)."""

    def __init__(self):
        self.first_token_time: float | None = None

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        if self.first_token_time is None:
            torch.cuda.synchronize()
            self.first_token_time = time.perf_counter()
        return scores


class HFEngine:
    """Load a HuggingFace causal-LM and generate with wall-clock timing."""

    def __init__(
        self,
        model_name_or_path: str,
        attn_implementation: str = "eager",
        dtype: torch.dtype = torch.float16,
        device_map: str = "auto",
    ):
        print(f"Loading model {model_name_or_path} (attn={attn_implementation}) ...")
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name_or_path, trust_remote_code=True,
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            attn_implementation=attn_implementation,
            torch_dtype=dtype,
            device_map=device_map,
            trust_remote_code=True,
        )
        self.model.eval()
        self.device = next(self.model.parameters()).device
        print(f"Model loaded on {self.device}")

    # ------------------------------------------------------------------
    def warmup(self, n_tokens: int = 64):
        """Short generation to trigger CUDA kernel compilation."""
        print(f"Warming up ({n_tokens} tokens) ...")
        inputs = self.tokenizer("Hello", return_tensors="pt").to(self.device)
        with torch.no_grad():
            self.model.generate(**inputs, max_new_tokens=n_tokens, do_sample=False)
        torch.cuda.synchronize()
        print("Warmup done.")

    # ------------------------------------------------------------------
    def generate_with_timing(
        self, prompt: str, target_output_tokens: int, max_ctx: int,
    ) -> dict:
        """Generate *target_output_tokens* tokens and return timing dict.

        Returns
        -------
        dict with keys: ttft_s, e2e_s, decode_s, actual_output_tokens,
                        prompt_len_tokens, error
        """
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        prompt_len = inputs["input_ids"].shape[1]

        # Clamp target so prompt + output fits within max_ctx
        safety = 64
        effective_target = target_output_tokens
        if prompt_len + effective_target + safety > max_ctx:
            effective_target = max_ctx - prompt_len - safety
        if effective_target <= 0:
            return dict(
                ttft_s=float("nan"), e2e_s=float("nan"), decode_s=float("nan"),
                actual_output_tokens=0, prompt_len_tokens=prompt_len,
                error="prompt too long",
            )

        timer = FirstTokenTimer()

        torch.cuda.synchronize()
        t_start = time.perf_counter()

        try:
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=effective_target,
                    min_new_tokens=effective_target,
                    do_sample=False,
                    logits_processor=LogitsProcessorList([timer]),
                )
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            return dict(
                ttft_s=float("nan"), e2e_s=float("nan"), decode_s=float("nan"),
                actual_output_tokens=0, prompt_len_tokens=prompt_len,
                error="CUDA OOM",
            )

        torch.cuda.synchronize()
        t_end = time.perf_counter()

        actual_output = outputs.shape[1] - prompt_len
        ttft = (timer.first_token_time - t_start) if timer.first_token_time else float("nan")
        e2e = t_end - t_start
        decode = (e2e - ttft) if timer.first_token_time else float("nan")

        return dict(
            ttft_s=ttft, e2e_s=e2e, decode_s=decode,
            actual_output_tokens=actual_output, prompt_len_tokens=prompt_len,
            error=None,
        )
