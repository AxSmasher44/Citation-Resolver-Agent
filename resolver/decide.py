"""Route (code), decide (model, hard cases only), verify (code), rewrite (model proposes).

The model never types an identifier. It returns an index into the numbered
candidate list; code copies every returned field from the source record.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Optional

from .dedupe import Group
from .model import ModelClient
from .parse import Parsed
from .records import surname_match, title_similarity
from .runlog import RunLog
from .sources import SourceQuery


# ---- route ---------------------------------------------------------------

def route(groups: list[Group], cfg: dict, log: RunLog) -> str:
    a = cfg["agent"]
    if not groups:
        r, why = "retry", "no candidates left after filter"
    elif len(groups) == 1 and groups[0].chosen and groups[0].chosen.deviations:
        r, why = "decide", "only match differs from the input after a relaxed check, so the model must confirm it"
    elif len(groups) == 1 and groups[0].chosen and groups[0].score >= a["auto_accept_score"]:
        r, why = "accept_code", f"one group with score {groups[0].score:.2f} >= {a['auto_accept_score']}"
    else:
        r, why = "decide", f"{len(groups)} group(s), top score {groups[0].score:.2f}"
    log.event("route", "route", decision=r, reason=why)
    return r


# ---- decide (model) ------------------------------------------------------

DECIDE_SYSTEM = """You pick which candidate record is the paper a messy citation refers to.
You get the raw input, the fields parsed from it, an optional topic phrase, and numbered candidates.

Rules:
- Return the candidate's number in "choice", or -1 if none fits.
- Prefer matching title, first author and year. The topic phrase may only break ties
  between otherwise similar candidates; never use it to override a clear mismatch in
  author, year or title.
- confidence is one of: high, medium, low.
- used_context is true only if the topic phrase changed your choice.
- A candidate with "differs_from_input" matched only after a check was relaxed. Choose it only
  if the remaining evidence clearly identifies the cited paper (for example the same work
  published in a later year, or the same paper under its original-language title).
- reason: one or two sentences naming the evidence. Return JSON only."""

DECIDE_SCHEMA = {
    "type": "object",
    "properties": {
        "choice": {"type": "integer"},
        "confidence": {"type": "string", "description": "high, medium or low"},
        "used_context": {"type": "boolean"},
        "reason": {"type": "string"},
    },
    "required": ["choice", "confidence", "used_context", "reason"],
}


@dataclass
class Decision:
    group: Optional[Group]
    decided_by: str                 # "code" | "model"
    confidence: Optional[str]
    used_context: bool = False
    reason: str = ""
    shown: list[Group] = field(default_factory=list)


def _candidate_view(i: int, g: Group) -> dict:
    r = g.representative
    view = {"number": i, "title": r.title, "authors": r.authors[:6], "year": r.year, "venue": r.venue,
            "type": r.record_type, "source": r.source, "duplicate_records": len(g.members) - 1}
    if r.deviations:
        view["differs_from_input"] = r.deviations
    if r.linked_record is not None:
        view["published_version_of_arxiv"] = r.linked_record.identifier
    return view


def decide(groups: list[Group], p: Parsed, cfg: dict, model: ModelClient, log: RunLog) -> Decision:
    shown = groups[: cfg["agent"]["max_candidates_to_model"]]
    fields = {k: v for k, v in p.to_dict().items() if k in ("title", "first_author", "authors", "venue", "year")}
    prompt = json.dumps({
        "raw_input": p.raw, "parsed_fields": fields, "topic_phrase": p.topic or "",
        "candidates": [_candidate_view(i, g) for i, g in enumerate(shown)],
    }, ensure_ascii=False, indent=1)
    res = model.generate_json(step="decide", system=DECIDE_SYSTEM, prompt=prompt, schema=DECIDE_SCHEMA, log=log)
    d = res.data
    choice = d.get("choice")
    conf = d.get("confidence") if d.get("confidence") in ("high", "medium", "low") else None
    g = shown[choice] if isinstance(choice, int) and 0 <= choice < len(shown) else None
    dec = Decision(group=g, decided_by="model", confidence=conf, used_context=bool(d.get("used_context")),
                   reason=str(d.get("reason") or ""), shown=shown)
    log.event("decide", "decision", choice=choice, valid_index=g is not None, confidence=conf,
              confidence_raw=d.get("confidence"), used_context=dec.used_context, reason=dec.reason)
    return dec


def code_accept(groups: list[Group]) -> Decision:
    return Decision(group=groups[0], decided_by="code", confidence=None,
                    reason="single strong match accepted by code", shown=groups[:1])


# ---- verify (code) -------------------------------------------------------

def _field_problems(c, p: Parsed, a: dict) -> list[tuple[str, str]]:
    out = []
    if p.year and c.year and abs(p.year - c.year) > a["year_slack"]:
        out.append(("year", f"year mismatch: {c.year} vs parsed {p.year}"))
    if p.first_author and c.authors and not surname_match(p.first_author, c.authors[0], a["author_similarity"]):
        out.append(("first_author", f"first author mismatch: {c.authors[0]} vs parsed {p.first_author}"))
    if p.title and title_similarity(p.title, c.title) < a["filter_title_similarity"]:
        out.append(("title", "title mismatch"))
    return out


def verify(dec: Decision, p: Parsed, cfg: dict, log: RunLog, constraints=None) -> tuple[bool, list[str]]:
    a = cfg["agent"]
    problems = []
    checked_against = "input"
    if dec.group is None:
        problems.append("no valid candidate chosen")
    elif dec.group.chosen is None:
        problems.append(dec.group.choice_reason or "group has no chosen record")
    else:
        c = dec.group.chosen
        if c.deviations:
            if constraints is None or not constraints.active():
                problems.append("record differs from the input but no check was changed")
            else:
                p, checked_against = constraints.effective(), "changed checks"
                if dec.decided_by != "model":
                    problems.append("a relaxed match must be confirmed by the model")
        field_problems = _field_problems(c, p, a)
        if c.linked_record is not None and field_problems:
            # published version reached through its arXiv record: a check passes if either record passes it
            via = dict(_field_problems(c.linked_record, p, a))
            field_problems = [(k, m) for k, m in field_problems if k in via]
            checked_against = f"published record and its arXiv record {c.linked_record.identifier}"
        problems.extend(m for _, m in field_problems)
        if dec.decided_by == "model" and dec.confidence is None:
            problems.append("model confidence missing or not high/medium/low")
        mode = a["cant_tell"]
        low_conf = dec.decided_by == "model" and dec.confidence == "low"
        low_score = dec.group.score < a["min_accept_score"]
        if mode in ("both", "model") and low_conf:
            problems.append("can't tell: model confidence low")
        if mode in ("both", "score") and low_score:
            problems.append(f"can't tell: score {dec.group.score:.2f} below {a['min_accept_score']}")
    ok = not problems
    log.event("verify", "verify", ok=ok, problems=problems, decided_by=dec.decided_by,
              checked_against=checked_against)
    return ok, problems


# ---- rewrite (model proposes, code runs) ----------------------------------

REWRITE_SYSTEM = """A search for a cited paper failed. Propose ONE different search.
You get the raw input, the parsed fields, the topic phrase, the searches already tried and a
summary of what came back. Change something meaningful: drop the venue, search the title alone,
correct an author spelling, guess the paper's real title from an informal description, or use
topic words. Use "" for fields you leave out. year is four digits or "".

Results are checked against the citation's year, first author and title. If you believe one of
those is wrong in the citation (for example the paper was published in a different year, or it
is indexed under its original-language title), list it in "changes":
  {"check": "year" | "first_author", "action": "relax", "reason": "..."}   to stop checking it
  {"check": "year" | "first_author" | "title", "action": "replace", "reason": "..."}
      to check against the value you put in this search instead.
Title can only be replaced, not relaxed. At most one check can be relaxed in total, and title
and first author can't both be changed. Leave "changes" empty if nothing should change.
Return JSON only."""

REWRITE_SCHEMA = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "first_author": {"type": "string"},
        "year": {"type": "string"},
        "venue": {"type": "string"},
        "free_text": {"type": "string"},
        "rationale": {"type": "string"},
        "changes": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "check": {"type": "string", "description": "year, first_author or title"},
                    "action": {"type": "string", "description": "relax or replace"},
                    "reason": {"type": "string"},
                },
                "required": ["check", "action", "reason"],
            },
        },
    },
    "required": ["title", "first_author", "year", "venue", "free_text", "rationale", "changes"],
}


def propose_rewrite(p: Parsed, tried: list[dict], last_summary: dict, model: ModelClient,
                    log: RunLog, changes_in_force: Optional[list] = None) -> tuple[SourceQuery, str, list]:
    fields = {k: v for k, v in p.to_dict().items() if k in ("title", "first_author", "authors", "venue", "year")}
    prompt = json.dumps({"raw_input": p.raw, "parsed_fields": fields, "topic_phrase": p.topic or "",
                         "searches_tried": tried, "last_results": last_summary,
                         "check_changes_in_force": changes_in_force or []}, ensure_ascii=False, indent=1)
    d = model.generate_json(step="rewrite", system=REWRITE_SYSTEM, prompt=prompt, schema=REWRITE_SCHEMA, log=log).data

    def s(k: str) -> Optional[str]:
        v = d.get(k)
        return v.strip() or None if isinstance(v, str) else None

    y = s("year")
    q = SourceQuery(title=s("title"), first_author=s("first_author"),
                    year=int(y) if y and y.isdigit() and len(y) == 4 else None,
                    venue=s("venue"), free_text=s("free_text"))
    changes = d.get("changes") if isinstance(d.get("changes"), list) else []
    return q, s("rationale") or "", changes
