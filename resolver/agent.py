"""Orchestration: one run = one input string.

input -> parse -> search Crossref -> filter -> dedupe -> route -> decide -> verify
      -> (not resolved: model proposes a rewrite, shared budget of agent.max_rewrites,
          Crossref first; once rewrites are used up, one arXiv search) -> output

Candidates kept by the filter are pooled across all searches in the run, so
dedupe and decide always see everything found so far, from both sources.
"""
from __future__ import annotations

import threading
import traceback
from pathlib import Path
from typing import Any, Optional

from . import decide as D
from . import dedupe, filters, parse as P, published, relax
from .sources import arxiv as arxiv_mod
from .config import path_in_base, redacted
from .model import ModelClient, ModelNotConfigured
from .ratelimit import BudgetExhausted
from .records import Candidate, is_preprint
from .runlog import RunLog
from .sources import SourceQuery

_current = threading.local()

PLAN = [
    "parse the input into topic phrase and citation fields (model)",
    "if the input contains an arXiv ID: fetch that arXiv record first",
    "search Crossref with the parsed fields",
    "filter out records that cannot be the paper (code, every drop logged)",
    "group duplicate records and pick one per group (code)",
    "route: accept a single strong match in code, otherwise ask the model to decide",
    "verify the choice against the parsed fields and the can't-tell rule (code)",
    "if unresolved: model proposes a rewritten query (shared limit), Crossref first, then one arXiv search;"
    " a rewrite may relax or replace a check, within code-enforced limits",
    "for arXiv records that point to a published DOI: look that DOI up in Crossref",
    "return the identifier and fields copied from the source record, with warnings",
]


def on_limiter_wait(limiter: str, reason: str, seconds: float) -> None:
    """Limiter callback: log the wait into the run that is waiting (thread-local)."""
    log: Optional[RunLog] = getattr(_current, "log", None)
    if log is not None:
        log.counts["rate_limit_waits"] += 1
        log.wait_seconds += seconds
        log.event("rate_limit", "rate_limit_wait", limiter=limiter, reason=reason, seconds=round(seconds, 3))


class Agent:
    def __init__(self, cfg: dict, *, model: Optional[ModelClient], crossref: Any, arxiv: Any,
                 log_dir: Optional[Path] = None):
        self.cfg = cfg
        self.model = model
        self.crossref = crossref
        self.arxiv = arxiv
        self.log_dir = log_dir or path_in_base(cfg, cfg["logging"]["dir"])

    def _need_model(self) -> ModelClient:
        if self.model is None:
            raise ModelNotConfigured("this step needs the model, and no model is configured")
        return self.model

    def resolve(self, text: str, run_id: Optional[str] = None) -> dict:
        log = RunLog(self.log_dir, run_id)
        _current.log = log
        log.event("run", "run_start", input=text, config=redacted(self.cfg))
        log.event("run", "plan", steps=PLAN)
        try:
            out = self._resolve(text, log)
        except BudgetExhausted as exc:
            out = {"status": "budget_exhausted", "error": str(exc)}
        except ModelNotConfigured as exc:
            out = {"status": "error", "error_type": "ModelNotConfigured", "error": str(exc)}
        except Exception as exc:  # noqa: BLE001 - a failed run is logged, the batch continues
            out = {"status": "error", "error_type": type(exc).__name__, "error": str(exc)}
            log.event("run", "exception", traceback=traceback.format_exc())
        finally:
            _current.log = None
        out = {"run_id": log.run_id, "input": text} | out | {
            "elapsed_seconds": log.elapsed(), "tokens": log.tokens, "counts": log.counts,
            "rate_limit_wait_seconds": round(log.wait_seconds, 3), "log_file": str(log.path)}
        log.event("run", "final_output", output=out)
        return out

    # ---------------------------------------------------------------
    def _resolve(self, text: str, log: RunLog) -> dict:
        a = self.cfg["agent"]
        p = P.parse(text, self._need_model(), log) if a["use_parse"] else P.raw_mode(text, log)
        q0 = initial_query(p)
        log.event("search", "initial_query", query=q0.to_dict())

        pool: dict[str, Candidate] = {}
        tried_keys: set[tuple] = set()
        tried: list[dict] = []
        rewrites_used = 0
        sources_searched: list[str] = []
        last_groups: list[dedupe.Group] = []
        last_problems: list[str] = []
        source, q = "crossref", q0
        constraints = relax.Constraints(p, self.cfg)
        feature = a.get("arxiv_published_lookup", False)

        def evaluate(cands: list[Candidate], src: str, query: dict) -> Optional[dict]:
            """Filter the new candidates, pool them, then dedupe, route, decide and verify."""
            nonlocal last_groups, last_problems
            kept = filters.apply(cands, p, self.cfg, log, src, constraints)
            if feature and src == "arxiv":
                pubs = published.follow_dois(cands, self.crossref, p, self.cfg, log, sources_searched)
                kept_pubs = filters.apply(pubs, p, self.cfg, log, "crossref-doi", constraints)
                kept += kept_pubs + published.keep_linked(pubs, kept_pubs, kept, p, self.cfg, log)
            tried.append({"source": src, "query": query, "received": len(cands), "kept": len(kept)})
            for c in kept:
                pool[c.key()] = c
            last_groups = dedupe.group(list(pool.values()), self.cfg, log)
            r = D.route(last_groups, self.cfg, log)
            dec = None
            if r == "accept_code":
                dec = D.code_accept(last_groups)
            elif r == "decide":
                dec = D.decide(last_groups, p, self.cfg, self._need_model(), log)
            if dec is not None:
                ok, last_problems = D.verify(dec, p, self.cfg, log, constraints)
                if ok:
                    return resolved(dec, last_groups, p, self.cfg, rewrites_used, sources_searched)
            return None

        ids = arxiv_mod.find_ids(text) if feature else []
        log.event("run", "plan_for_input", steps=input_plan(p, q0, ids, self.cfg, feature))
        provisional: Optional[dict] = None   # a preprint answer, held while arXiv is checked for a published one
        if ids:
            log.event("search", "arxiv_id_lookup", ids=ids, reason="the input contains arXiv ID(s)")
            cands = self.arxiv.lookup_ids(ids, log)
            sources_searched.append("arxiv-id")
            out = evaluate(cands, "arxiv", {"id_list": ids})
            if out:
                return out

        while True:
            key = q.key(source)
            if key in tried_keys or q.is_empty():
                log.event("rewrite", "query_refused", source=source, query=q.to_dict(),
                          reason="empty query" if q.is_empty() else "already tried in this run")
            else:
                tried_keys.add(key)
                client = self.crossref if source == "crossref" else self.arxiv
                cands = client.search(q, log)
                sources_searched.append(source)
                if (feature and source == "arxiv" and not cands and q.title and q.first_author
                        and not arxiv_mod.is_collaboration(q.first_author)):  # feature only
                    log.event("search", "arxiv_title_only_retry",
                              reason=f"arXiv found nothing with author {q.first_author!r}; many papers list a "
                                     "collaboration as first author on arXiv")
                    cands = self.arxiv.search(q, log, use_author=False)
                    sources_searched.append("arxiv")
                out = evaluate(cands, source, q.to_dict())
                if out and feature and source == "crossref" and out.get("is_preprint"):
                    provisional = out
                    log.event("search", "published_check", to="arxiv", provisional=out["identifier"],
                              reason="the best match is a preprint; checking arXiv for a published version "
                                     "before answering")
                    source, q = "arxiv", q0
                    continue
                if out:
                    if provisional is not None:
                        log.event("search", "published_check_result", found_published=not out.get("is_preprint"),
                                  answer=out["identifier"])
                    return out
            if provisional is not None:
                # arXiv found nothing better: answer with the preprint (sources_searched is the same list)
                log.event("search", "published_check_result", found_published=False, answer=provisional["identifier"])
                return provisional

            # not resolved: rewrite (Crossref only, shared budget), else one arXiv search, else stop
            if source == "crossref" and rewrites_used < a["max_rewrites"]:
                rewrites_used += 1
                log.counts["rewrites"] += 1
                q, why, changes = D.propose_rewrite(p, tried, summarize(last_groups, last_problems),
                                                    self._need_model(), log, constraints.summary())
                log.event("rewrite", "rewrite_proposed", number=rewrites_used, limit=a["max_rewrites"],
                          source=source, query=q.to_dict(), rationale=why, proposed_changes=changes)
                if a.get("rewrite_check_changes", True):
                    constraints.propose(changes, q, log)
                elif changes:
                    log.event("rewrite", "check_changes_disabled", ignored=changes,
                              reason="agent.rewrite_check_changes = false (Phase 2 'before' behaviour): "
                                     "results are still judged against the original parse")
                continue
            if source == "crossref":
                source, q = "arxiv", q0
                log.event("search", "fallback", to="arxiv", reason="no acceptable Crossref candidate, rewrites used up")
                continue
            break

        status = "ambiguous" if pool else "not_found"
        return {
            "status": status,
            "reason": "; ".join(last_problems) or ("no candidates survived the filter" if not pool else "unresolved"),
            "closest": [g.representative.brief() for g in last_groups[:3]],
            "rewrites_used": rewrites_used, "sources_searched": sources_searched,
            "parsed": p.to_dict(),
        }


def input_plan(p: P.Parsed, q0: SourceQuery, ids: list[str], cfg: dict, feature: bool) -> list[str]:
    """The concrete plan for this input, written to the log right after parsing."""
    from .sources.crossref import bibliographic_text
    a = cfg["agent"]
    steps = []
    if ids:
        steps.append(f"fetch arXiv record(s) {', '.join(ids)} by ID; if one points to a published DOI, "
                     "look that DOI up in Crossref")
    text = bibliographic_text(q0)
    steps.append(f'search Crossref for "{text}"' + (f', author "{q0.first_author}"' if q0.first_author else ""))
    checks = []
    if p.year:
        checks.append(f"year {p.year} (±{a['year_slack']})")
    if p.first_author:
        checks.append(f"first author {p.first_author}")
    if p.title:
        checks.append(f"title similar to \"{p.title}\" (≥ {a['filter_title_similarity']})")
    elif not p.has_fields:
        checks.append(f"title words found in the input (≥ {a['filter_title_similarity']})")
    types = ", ".join(a["published_types"] + a["preprint_types"])
    steps.append("keep records with " + (", ".join(checks) + "; " if checks else "") + f"type {types}; "
                 "drop figure/table fragments")
    steps.append(f"group duplicates (policy: {a['duplicate_policy']}), preferring a published version over a preprint")
    steps.append(f"accept a single match with score ≥ {a['auto_accept_score']} in code; otherwise the model picks, "
                 f"and the answer needs score ≥ {a['min_accept_score']} and a confidence above low")
    if feature:
        steps.append("if the best match is a preprint: check arXiv for a published version before answering")
    steps.append(f"if nothing fits: up to {a['max_rewrites']} rewritten Crossref searches (a rewrite may relax "
                 f"year or first author, at most {a['max_relaxations']}, or replace the title)")
    if text or q0.first_author:
        ax = ax_query(q0, feature)
        tail = "; if nothing comes back, retry by title only" if feature and q0.title and q0.first_author else ""
        steps.append(f"then search arXiv with {ax}{tail}" + ("; follow any published DOI into Crossref" if feature else ""))
    return steps


def ax_query(q0: SourceQuery, feature: bool = True) -> str:
    sq = arxiv_mod.build_search_query(q0, collab_aware=feature)
    return f"`{sq}`" if sq else "(no usable query)"


def initial_query(p: P.Parsed) -> SourceQuery:
    if p.parsed_by == "none" or not p.has_fields:
        return SourceQuery(free_text=p.raw)
    return SourceQuery(title=p.title, first_author=p.first_author, year=p.year, venue=p.venue)


def summarize(groups: list[dedupe.Group], problems: list[str]) -> dict:
    return {"top_candidates": [g.representative.brief() for g in groups[:5]], "verify_problems": problems}


def resolved(dec: D.Decision, groups: list[dedupe.Group], p: P.Parsed, cfg: dict,
             rewrites_used: int, sources_searched: list[str]) -> dict:
    g = dec.group
    c = g.chosen
    warnings = list(g.warnings)
    if p.corrections:
        warnings.append("Input was corrected while parsing: " + "; ".join(p.corrections))
    return {
        "status": "resolved",
        "identifier": c.identifier, "id_type": c.id_type, "source": c.source,
        "title": c.title, "authors": c.authors, "year": c.year, "date": c.date,
        "record_type": c.record_type, "is_preprint": is_preprint(c, cfg), "url": c.url,
        "score": round(g.score, 3), "decided_by": dec.decided_by, "confidence": dec.confidence,
        "used_context": dec.used_context, "reason": dec.reason, "warnings": warnings,
        "relaxed": c.relaxed, "deviations": c.deviations,
        "found_via_arxiv": c.linked_record.identifier if c.linked_record is not None else None,
        "duplicates": [m.brief() for m in g.members if m is not c], "duplicate_links": g.links,
        "runners_up": [o.representative.brief() for o in groups if o is not g][:3],
        "rewrites_used": rewrites_used, "sources_searched": sources_searched, "parsed": p.to_dict(),
    }
