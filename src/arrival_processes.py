# -*- coding: utf-8 -*-
"""
arrival_processes.py
--------------------
Arrival-process generators used by ``client_loadgen.py``. Each generator
schedules when each request should be *issued*; the worker pool that
consumes the schedule still does the actual HTTP send.

Three modes:

  burst        - emit all N requests immediately (legacy behaviour).
  closed_loop  - keep at most ``concurrency`` in flight; replenish on
                 completion. Models a fixed-concurrency steady-state.
  poisson      - open-loop arrivals at rate ``rate_rps`` for ``duration_s``
                 seconds; inter-arrival times are Exp(1/rate).

Each yields tuples ``(local_index, scheduled_arrival_t)`` where
``scheduled_arrival_t`` is the (monotonic) wall time at which the worker
should begin the request. ``burst`` and ``closed_loop`` use t=0 since the
worker is gated by a semaphore rather than a clock; ``poisson`` issues
real sleeps.

Caller pattern::

    sched = make_schedule("poisson", n=None, rate_rps=10, duration_s=60, seed=2025)
    async for idx, t in sched:
        # block until t (relative to start) before launching
        ...
"""
from __future__ import annotations

import asyncio
import time
from typing import AsyncIterator, Tuple

import numpy as np

ArrivalTuple = Tuple[int, float]


async def burst(n: int) -> AsyncIterator[ArrivalTuple]:
    """Emit n indices immediately. Worker pool gates execution."""
    for i in range(n):
        yield i, 0.0


async def closed_loop(n: int) -> AsyncIterator[ArrivalTuple]:
    """Same as burst at the schedule level; concurrency cap is enforced by
    the consumer's semaphore. Kept as a separate function so callers can
    branch on ``arrival_process`` without special cases.
    """
    for i in range(n):
        yield i, 0.0


async def poisson(rate_rps: float, duration_s: float, seed: int = 2025,
                  max_requests: int | None = None) -> AsyncIterator[ArrivalTuple]:
    """Open-loop Poisson arrivals.

    Args:
      rate_rps:  requests per second (lambda).
      duration_s: how long to keep emitting.
      seed: RNG seed for inter-arrival samples.
      max_requests: hard cap to avoid runaway in pathological configs.
    """
    if rate_rps <= 0:
        return
    rng = np.random.default_rng(seed)
    t0 = time.monotonic()
    deadline = t0 + duration_s
    i = 0
    next_t = t0
    while True:
        gap = float(rng.exponential(1.0 / rate_rps))
        next_t += gap
        if next_t >= deadline:
            return
        if max_requests is not None and i >= max_requests:
            return
        # sleep until scheduled time
        sleep_for = next_t - time.monotonic()
        if sleep_for > 0:
            await asyncio.sleep(sleep_for)
        # arrival_t reported as relative seconds since t0
        yield i, next_t - t0
        i += 1


def make_schedule(kind: str, *, n: int | None = None, rate_rps: float | None = None,
                  duration_s: float | None = None, seed: int = 2025,
                  max_requests: int | None = None) -> AsyncIterator[ArrivalTuple]:
    """Factory used by client_loadgen so the YAML/CLI knob is the only switch.

    ``kind`` is one of {"burst", "closed_loop", "poisson"}.
    """
    kind = (kind or "burst").lower()
    if kind == "burst":
        if n is None:
            raise ValueError("burst arrival requires n=<num_requests>")
        return burst(n)
    if kind == "closed_loop":
        if n is None:
            raise ValueError("closed_loop arrival requires n=<num_requests>")
        return closed_loop(n)
    if kind == "poisson":
        if rate_rps is None or duration_s is None:
            raise ValueError("poisson arrival requires rate_rps and duration_s")
        return poisson(rate_rps=rate_rps, duration_s=duration_s, seed=seed,
                       max_requests=max_requests)
    raise ValueError(f"unknown arrival_process: {kind!r}")


__all__ = ["burst", "closed_loop", "poisson", "make_schedule"]
