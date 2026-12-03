"""Retrieval tools: Crossref (first) and arXiv (fallback)."""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Callable, Optional

import httpx

from ..backoff import call_with_backoff, parse_retry_after
from ..ratelimit import Limiter
from ..records import norm_surname, norm_text
from ..runlog import RunLog


@dataclass
class SourceQuery:
    """A search request in source-neutral fields. Each client builds its own query from it."""
    title: Optional[str] = None
    first_author: Optional[str] = None
    year: Optional[int] = None
    venue: Optional[str] = None
    free_text: Optional[str] = None

    def key(self, source: str) -> tuple:
        """Identity used to refuse running the same query twice in one run."""
        return (source, norm_text(self.title), norm_surname(self.first_author), self.year,
                norm_text(self.venue), norm_text(self.free_text))

    def is_empty(self) -> bool:
        return not any([self.title, self.first_author, self.venue, self.free_text])

    def to_dict(self) -> dict:
        return asdict(self)


class RetryableHTTP(Exception):
    def __init__(self, status: int, retry_after: Optional[float]):
        super().__init__(f"HTTP {status}")
        self.status = status
        self.retry_after = retry_after


def classify_http(exc: BaseException) -> tuple[bool, Optional[float]]:
    if isinstance(exc, RetryableHTTP):
        return True, exc.retry_after
    if isinstance(exc, httpx.TransportError):
        return True, None
    return False, None


def limited_get(
    *,
    http: httpx.Client,
    url: str,
    params: dict,
    limiter: Limiter,
    retry_cfg: dict,
    log: RunLog,
    tool: str,
    sleep: Callable[[float], None] = time.sleep,
) -> httpx.Response:
    """GET through the shared limiter, retrying 429/5xx/transport errors with backoff."""

    def once() -> httpx.Response:
        with limiter.slot():
            resp = http.get(url, params=params)
        if resp.status_code == 429 or resp.status_code >= 500:
            raise RetryableHTTP(resp.status_code, parse_retry_after(resp.headers.get("retry-after")))
        resp.raise_for_status()
        return resp

    def on_retry(attempt: int, exc: BaseException, delay: float) -> None:
        log.counts["retries"] += 1
        log.event("tool", "retry_backoff", tool=tool, attempt=attempt, error=str(exc), delay_seconds=round(delay, 2))

    return call_with_backoff(
        once, classify=classify_http, max_attempts=retry_cfg["max_attempts"],
        base_delay=retry_cfg["base_delay_seconds"], max_delay=retry_cfg["max_delay_seconds"],
        sleep=sleep, on_retry=on_retry,
    )
