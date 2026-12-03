"""Batch runner: many inputs in parallel threads, one log file per run.

cases.jsonl, one object per line:
  {"id": "...", "input": "...", "expected": [{"id_type": "doi"|"arxiv", "id": "..."}],
   "expected_status": "not_found" or ["not_found", "ambiguous"], "category": "...", "notes": "..."}
"expected", "expected_status" and "category" are optional and only used by the scorer.
"""
from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from .config import path_in_base


def read_cases(path: Path) -> list[dict]:
    cases = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        c = json.loads(line)
        if "input" not in c:
            raise ValueError(f"{path}:{n}: case has no 'input'")
        c.setdefault("id", f"case-{n}")
        cases.append(c)
    return cases


def run_batch(cfg: dict, cases: list[dict], resolve: Callable[[str, str], dict], label: str,
              usage_today: Callable[[], dict] | None = None) -> Path:
    """Run every case; stop submitting new cases once a daily budget is exhausted."""
    a = cfg["agent"]
    out_dir = path_in_base(cfg, cfg["logging"]["dir"]) / f"batch-{label}-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"
    out_dir.mkdir(parents=True, exist_ok=True)
    per_case = int(a.get("estimated_tokens_per_case") or 0)
    if per_case and usage_today:
        u = usage_today()
        if u.get("tpd"):
            remaining = u["tpd"] - u["tokens"]
            if remaining < per_case * len(cases):
                print(f"Budget guard: ~{per_case * len(cases)} tokens needed, {remaining} left today. "
                      f"Running only what fits.")
    stop = threading.Event()
    lock = threading.Lock()
    results_path = out_dir / "results.jsonl"

    def one(case: dict) -> dict:
        if stop.is_set():
            return {"case_id": case["id"], "status": "skipped", "reason": "daily budget exhausted earlier in batch"}
        res = resolve(case["input"], f"{case['id']}-{datetime.now(timezone.utc):%H%M%S%f}")
        if res.get("status") == "budget_exhausted":
            stop.set()
        return {"case_id": case["id"]} | res

    with ThreadPoolExecutor(max_workers=a["max_workers"]) as ex:
        futures = [ex.submit(one, c) for c in cases]
        for f in as_completed(futures):
            r = f.result()
            with lock, open(results_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
            print(f"{r['case_id']}: {r.get('status')} {r.get('identifier', '')}")
    return results_path
