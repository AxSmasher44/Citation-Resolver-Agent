"""Script-only baselines, for comparison with the agent on the same cases. No model calls.

A: Crossref top hit for the raw input.
B: raw input + a regex year, then the code filter (fragment DOIs, record type, year,
   title-word coverage), then the best remaining by our score.
"""
from __future__ import annotations

import re

from . import filters
from .parse import Parsed
from .runlog import RunLog
from .sources import SourceQuery


def _out(c, label: str, log: RunLog) -> dict:
    if c is None:
        res = {"status": "not_found", "baseline": label}
    else:
        res = {"status": "resolved", "baseline": label, "identifier": c.identifier, "id_type": c.id_type,
               "source": c.source, "title": c.title, "year": c.year, "record_type": c.record_type}
    res |= {"elapsed_seconds": log.elapsed(), "tokens": log.tokens, "counts": log.counts, "log_file": str(log.path)}
    log.event("run", "final_output", output=res)
    return res


def baseline_a(text: str, crossref, log: RunLog) -> dict:
    log.event("run", "run_start", input=text, baseline="A")
    cands = crossref.search(SourceQuery(free_text=text), log)
    return _out(cands[0] if cands else None, "A", log)


def baseline_b(text: str, crossref, cfg: dict, log: RunLog) -> dict:
    log.event("run", "run_start", input=text, baseline="B")
    p = Parsed(raw=text, parsed_by="none")
    m = re.search(r"\b(1[6-9]\d\d|20\d\d)\b", text)
    if m:
        p.year = int(m.group(1))
    cands = crossref.search(SourceQuery(free_text=text), log)
    kept = filters.apply(cands, p, cfg, log, "crossref")
    for c in kept:
        c.score = filters.coverage(text, c.title)
    kept.sort(key=lambda c: c.score, reverse=True)
    return _out(kept[0] if kept else None, "B", log)
