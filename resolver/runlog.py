"""One JSONL log file per run. Each line is one event a stranger can follow.

Event shape: {"ts", "run_id", "seq", "step", "event", "data"}
"""
from __future__ import annotations

import json
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class RunLog:
    def __init__(self, log_dir: Path, run_id: str | None = None):
        self.run_id = run_id or f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid.uuid4().hex[:6]}"
        log_dir.mkdir(parents=True, exist_ok=True)
        self.path = log_dir / f"{self.run_id}.jsonl"
        self._seq = 0
        self._lock = threading.Lock()
        self._t0 = time.perf_counter()
        self.tokens = {"prompt": 0, "output": 0, "thoughts": 0, "total": 0}
        self.counts = {"model_calls": 0, "tool_calls": 0, "rate_limit_waits": 0, "retries": 0, "rewrites": 0}
        self.wait_seconds = 0.0

    def event(self, step: str, event: str, **data: Any) -> None:
        with self._lock:
            self._seq += 1
            line = {
                "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                "run_id": self.run_id,
                "seq": self._seq,
                "step": step,
                "event": event,
                "data": data,
            }
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(line, ensure_ascii=False, default=str) + "\n")

    def add_tokens(self, usage: dict[str, int]) -> None:
        for k in self.tokens:
            self.tokens[k] += int(usage.get(k) or 0)

    def elapsed(self) -> float:
        return round(time.perf_counter() - self._t0, 3)
