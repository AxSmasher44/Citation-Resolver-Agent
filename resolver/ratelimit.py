"""Shared, thread-safe rate limiter.

One Limiter instance per external service (model, Crossref, arXiv), shared by
every run in a batch. It enforces, as configured:
  - requests per second / per minute (sliding windows)
  - minimum interval between request starts (arXiv: 3 s)
  - tokens per minute (reserve an estimate, reconcile with real usage)
  - requests and tokens per day (persisted, so a restart remembers usage)
  - a concurrency cap
Daily limits are never waited out: crossing one raises BudgetExhausted so a
batch stops cleanly instead of sleeping until tomorrow.
"""
from __future__ import annotations

import json
import math
import threading
import time
from collections import deque
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Callable, Iterator, Optional
from zoneinfo import ZoneInfo


class BudgetExhausted(Exception):
    pass


class Ticket:
    __slots__ = ("entry", "estimated", "actual")

    def __init__(self, entry: list, estimated: int):
        self.entry = entry          # [start_time, tokens] shared with the minute window
        self.estimated = estimated
        self.actual: Optional[int] = None


def _eff(limit: Optional[float], margin: float) -> Optional[int]:
    if not limit or limit < 0:
        return None
    return max(1, math.floor(limit * margin))


class Limiter:
    def __init__(
        self,
        name: str,
        *,
        rps: Optional[float] = None,
        rpm: Optional[float] = None,
        tpm: Optional[float] = None,
        rpd: Optional[float] = None,
        tpd: Optional[float] = None,
        min_interval: Optional[float] = None,
        concurrency: Optional[int] = None,
        margin: float = 1.0,
        state_path: Optional[Path] = None,
        reset_tz: str = "UTC",
        clock: Callable[[], float] = time.monotonic,
        wall: Callable[[], float] = time.time,
        sleep: Callable[[float], None] = time.sleep,
        on_wait: Optional[Callable[[str, str, float], None]] = None,
    ):
        self.name = name
        self.rps = _eff(rps, margin)
        self.rpm = _eff(rpm, margin)
        self.tpm = _eff(tpm, margin)
        self.rpd = _eff(rpd, margin)
        self.tpd = _eff(tpd, margin)
        self.min_interval = min_interval or 0.0
        self._sem = threading.BoundedSemaphore(concurrency) if concurrency else None
        self._lock = threading.Lock()
        self._sec: deque = deque()
        self._min: deque = deque()   # entries: [start_time, tokens]
        self._last_start: Optional[float] = None
        self._clock, self._wall, self._sleep = clock, wall, sleep
        self._on_wait = on_wait
        self._tz = ZoneInfo(reset_tz)
        self._state_path = state_path
        self._day, self._day_requests, self._day_tokens = self._load_state()
        self.waits: list[tuple[str, float]] = []

    # ---- daily state -------------------------------------------------
    def _today(self) -> str:
        return datetime.fromtimestamp(self._wall(), self._tz).strftime("%Y-%m-%d")

    def _load_state(self) -> tuple[str, int, int]:
        today = self._today()
        if self._state_path and self._state_path.exists():
            try:
                s = json.loads(self._state_path.read_text())
                if s.get("day") == today:
                    return today, int(s["requests"]), int(s["tokens"])
            except (ValueError, KeyError):
                pass
        return today, 0, 0

    def _save_state(self) -> None:
        if not self._state_path:
            return
        self._state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"day": self._day, "requests": self._day_requests, "tokens": self._day_tokens}))
        tmp.replace(self._state_path)

    def _roll_day(self) -> None:
        today = self._today()
        if today != self._day:
            self._day, self._day_requests, self._day_tokens = today, 0, 0

    @property
    def usage_today(self) -> dict:
        with self._lock:
            self._roll_day()
            return {"day": self._day, "requests": self._day_requests, "tokens": self._day_tokens,
                    "rpd": self.rpd, "tpd": self.tpd}

    # ---- acquire / reconcile ----------------------------------------
    def _needed_wait(self, now: float, est: int) -> tuple[float, str]:
        while self._sec and now - self._sec[0] >= 1.0:
            self._sec.popleft()
        while self._min and now - self._min[0][0] >= 60.0:
            self._min.popleft()
        waits = []
        if self.min_interval and self._last_start is not None:
            w = self._last_start + self.min_interval - now
            if w > 0:
                waits.append((w, "min_interval"))
        if self.rps and len(self._sec) >= self.rps:
            waits.append((self._sec[0] + 1.0 - now, "requests_per_second"))
        if self.rpm and len(self._min) >= self.rpm:
            waits.append((self._min[0][0] + 60.0 - now, "requests_per_minute"))
        if self.tpm:
            used = sum(e[1] for e in self._min)
            if used + est > self.tpm:
                # wait until enough old entries expire
                freed, w = 0, 0.0
                for t, tok in self._min:
                    freed += tok
                    w = t + 60.0 - now
                    if used - freed + est <= self.tpm:
                        break
                waits.append((w, "tokens_per_minute"))
        if not waits:
            return 0.0, ""
        w, reason = max(waits)
        return max(w, 0.001), reason

    def acquire(self, est_tokens: int = 0) -> Ticket:
        if self.tpm and est_tokens > self.tpm:
            raise ValueError(f"{self.name}: one request needs ~{est_tokens} tokens, above the per-minute limit {self.tpm}")
        while True:
            with self._lock:
                self._roll_day()
                if self.rpd and self._day_requests + 1 > self.rpd:
                    raise BudgetExhausted(f"{self.name}: daily request budget used ({self._day_requests}/{self.rpd})")
                if self.tpd and self._day_tokens + est_tokens > self.tpd:
                    raise BudgetExhausted(f"{self.name}: daily token budget used ({self._day_tokens}+{est_tokens} > {self.tpd})")
                now = self._clock()
                wait, reason = self._needed_wait(now, est_tokens)
                if wait == 0.0:
                    entry = [now, est_tokens]
                    self._sec.append(now)
                    self._min.append(entry)
                    self._last_start = now
                    self._day_requests += 1
                    self._day_tokens += est_tokens
                    self._save_state()
                    return Ticket(entry, est_tokens)
            self.waits.append((reason, wait))
            if self._on_wait:
                self._on_wait(self.name, reason, wait)
            self._sleep(wait)

    def reconcile(self, ticket: Ticket, actual_tokens: int) -> None:
        with self._lock:
            delta = actual_tokens - ticket.entry[1]
            ticket.entry[1] = actual_tokens
            ticket.actual = actual_tokens
            self._day_tokens = max(0, self._day_tokens + delta)
            self._save_state()

    @contextmanager
    def slot(self, est_tokens: int = 0) -> Iterator[Ticket]:
        """Hold a concurrency slot and a rate-limit reservation for one request."""
        if self._sem:
            self._sem.acquire()
        try:
            ticket = self.acquire(est_tokens)
            yield ticket
            if ticket.actual is not None:
                self.reconcile(ticket, ticket.actual)
        finally:
            if self._sem:
                self._sem.release()
