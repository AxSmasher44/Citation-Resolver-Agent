"""Retry a call on rate-limit (429) and server errors, with exponential backoff and jitter.

These retries repeat the SAME request. They are separate from, and never
count toward, the agent's query rewrites.
"""
from __future__ import annotations

import random
import time
from typing import Callable, Optional, TypeVar

T = TypeVar("T")

# classify(exc) -> (should_retry, retry_after_seconds or None)
Classifier = Callable[[BaseException], tuple[bool, Optional[float]]]


def call_with_backoff(
    fn: Callable[[], T],
    *,
    classify: Classifier,
    max_attempts: int,
    base_delay: float,
    max_delay: float,
    sleep: Callable[[float], None] = time.sleep,
    rand: Callable[[], float] = random.random,
    on_retry: Optional[Callable[[int, BaseException, float], None]] = None,
) -> T:
    attempt = 0
    while True:
        attempt += 1
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 - classify decides
            retry, after = classify(exc)
            if not retry or attempt >= max_attempts:
                raise
            if after is not None:
                delay = min(after, max_delay)
            else:
                delay = min(max_delay, base_delay * (2 ** (attempt - 1))) * (0.5 + rand() / 2)
            if on_retry:
                on_retry(attempt, exc, delay)
            sleep(delay)


def parse_retry_after(value: Optional[str]) -> Optional[float]:
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        return None
