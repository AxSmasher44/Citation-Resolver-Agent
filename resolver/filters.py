"""Filter step (code) and match scoring (code).

Each rule drops a candidate that cannot be the paper. Every drop is logged with
the rule that caused it, so a wrongly removed answer can be found later.
"""
from __future__ import annotations

import re

from .parse import Parsed
from .records import Candidate, coverage, surname_match, title_similarity
from .runlog import RunLog

FRAGMENT_DOI = re.compile(r"/(fig|figure|table|tab|mm)-?\d+[a-z]?$", re.I)


def first_failing_rule(c: Candidate, p: Parsed, cfg: dict) -> tuple[str, str] | None:
    a = cfg["agent"]
    if c.source == "crossref" and FRAGMENT_DOI.search(c.identifier):
        return "fragment_doi", "DOI points to a figure, table or supplementary file of another record"
    allowed = set(a["published_types"]) | set(a["preprint_types"])
    if c.source == "crossref" and c.record_type not in allowed:
        return "record_type", f"type {c.record_type!r} not in published or preprint types"
    if p.year and c.year and abs(p.year - c.year) > a["year_slack"]:
        return "year", f"year {c.year} differs from parsed {p.year} by more than {a['year_slack']}"
    if p.first_author and c.authors and not surname_match(p.first_author, c.authors[0], a["author_similarity"]):
        return "first_author", f"first author {c.authors[0]!r} does not match parsed {p.first_author!r}"
    if p.title:
        sim = title_similarity(p.title, c.title)
        if sim < a["filter_title_similarity"]:
            return "title_similarity", f"title similarity {sim:.2f} below {a['filter_title_similarity']}"
    elif not p.has_fields:
        cov = coverage(p.raw, c.title)
        if cov < a["filter_title_similarity"]:
            return "title_coverage", f"only {cov:.2f} of the title's words appear in the input"
    return None


def score(c: Candidate, p: Parsed, cfg: dict) -> float:
    """Weighted match score in [0, 1]. Weights are UNTUNED starting values."""
    a = cfg["agent"]
    parts: list[tuple[float, float]] = []
    if p.title:
        parts.append((0.6, title_similarity(p.title, c.title)))
    if p.first_author:
        if c.authors and surname_match(p.first_author, c.authors[0], a["author_similarity"]):
            v = 1.0
        elif any(surname_match(p.first_author, x, a["author_similarity"]) for x in c.authors):
            v = 0.5
        else:
            v = 0.0
        parts.append((0.25, v))
    if p.year:
        if c.year is None:
            v = 0.5
        elif c.year == p.year:
            v = 1.0
        elif abs(c.year - p.year) <= a["year_slack"]:
            v = 0.7
        else:
            v = 0.0
        parts.append((0.15, v))
    if not parts:
        return coverage(p.raw, c.title)
    return sum(w * v for w, v in parts) / sum(w for w, _ in parts)


def apply(cands: list[Candidate], p: Parsed, cfg: dict, log: RunLog, source: str,
          constraints=None) -> list[Candidate]:
    """Judge each candidate against the user's input; if it fails only because of a
    check that a rewrite changed, judge it again against the changed checks plus the
    stricter relaxed-match bar (see relax.py)."""
    from . import relax
    kept = []
    eff = constraints.effective() if constraints is not None and constraints.active() else None
    for c in cands:
        fail = first_failing_rule(c, p, cfg)
        if fail and eff is not None:
            fail_eff = first_failing_rule(c, eff, cfg)
            if fail_eff is None:
                strict = relax.strict_failure(c, eff, cfg)
                if strict:
                    log.event("filter", "filter_drop", source=source, rule="relaxed_match_too_weak",
                              detail=f"fails {fail[0]} on the input; with changed checks: {strict}",
                              candidate=c.brief())
                    continue
                c.relaxed = constraints.summary()
                c.deviations = relax.deviations(c, p, cfg)
                c.score = score(c, eff, cfg)
                log.event("filter", "filter_keep_relaxed", source=source, failed_on_input=fail[0],
                          changes=c.relaxed, deviations=c.deviations, candidate=c.brief())
                kept.append(c)
                continue
        if fail:
            log.event("filter", "filter_drop", source=source, rule=fail[0], detail=fail[1], candidate=c.brief())
            continue
        c.score = score(c, p, cfg)
        kept.append(c)
    log.event("filter", "filter_summary", source=source, received=len(cands), kept=len(kept),
              kept_ids=[c.identifier for c in kept],
              checks_in_force=constraints.summary() if constraints is not None else [])
    return kept
