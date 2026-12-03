"""Constraint changes proposed alongside a query rewrite (Phase 2 bug fix).

Bug it fixes: a rewrite could change the SEARCH (drop the year, try the
original-language title) but the filter kept judging every candidate against
the ORIGINAL parse, so the right record was retrieved and then dropped
(c17 AlexNet: year 2017 vs cited 2012; c19 Einstein: German title vs English).

Now the rewrite names which checks it changes, and code enforces the limits:
  - only year and first_author may be relaxed (check skipped)
  - year, first_author and title may be replaced (check against a new value);
    title can never be relaxed, so a relaxed match always has a title to check
  - at most agent.max_relaxations relaxed checks per run (default 1)
  - title and first_author can't both be changed
A record that only passes because of a change must also pass a stricter bar
(title similarity >= agent.relaxed_title_similarity, first author matching
when it is still checked), is never accepted by code without the model, and
carries a code-computed list of how it differs from the user's input.
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
from typing import Optional

from .parse import Parsed
from .records import Candidate, surname_match, title_similarity
from .runlog import RunLog
from .sources import SourceQuery

ALLOWED = {"year": ("relax", "replace"), "first_author": ("relax", "replace"), "title": ("replace",)}


@dataclass
class Change:
    check: str
    action: str                 # "relax" | "replace"
    value: object = None        # the replacement value (replace only)
    reason: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


class Constraints:
    def __init__(self, parsed: Parsed, cfg: dict):
        self.original = parsed
        self.cfg = cfg
        self.changes: dict[str, Change] = {}

    def active(self) -> bool:
        return bool(self.changes)

    def effective(self) -> Parsed:
        p = copy.copy(self.original)
        for ch in self.changes.values():
            setattr(p, ch.check, None if ch.action == "relax" else ch.value)
        return p

    def summary(self) -> list[dict]:
        return [c.to_dict() for c in self.changes.values()]

    def propose(self, raw: list, query: SourceQuery, log: RunLog) -> list[Change]:
        """Validate the model's proposed changes; apply the allowed ones. Every refusal is logged."""
        accepted, refused = [], []
        limit = self.cfg["agent"]["max_relaxations"]
        for item in raw or []:
            if not isinstance(item, dict):
                refused.append({"change": item, "why": "not an object"})
                continue
            check = str(item.get("check") or "").strip()
            action = str(item.get("action") or "").strip()
            reason = str(item.get("reason") or "").strip()
            entry = {"check": check, "action": action}
            if check not in ALLOWED or action not in ALLOWED[check]:
                refused.append(entry | {"why": f"allowed: {ALLOWED}"})
                continue
            if getattr(self.original, check) in (None, "", []):
                refused.append(entry | {"why": f"the input has no {check} to change"})
                continue
            value = None
            if action == "replace":
                value = getattr(query, check, None)
                if value in (None, ""):
                    refused.append(entry | {"why": f"replace needs a {check} value in the new search"})
                    continue
                if check == "title" and title_similarity(value, self.original.title) >= 0.99:
                    refused.append(entry | {"why": "replacement title is the same as the input's"})
                    continue
            prev = self.changes.get(check)
            if prev and prev.action == action and prev.value == value:
                continue  # already in force
            relaxed_now = sum(1 for c in self.changes.values() if c.action == "relax" and c.check != check)
            if action == "relax" and relaxed_now + 1 > limit:
                refused.append(entry | {"why": f"at most {limit} relaxed check(s) per run"})
                continue
            other = {"title": "first_author", "first_author": "title"}.get(check)
            if other and other in self.changes:
                refused.append(entry | {"why": "title and first author can't both be changed"})
                continue
            ch = Change(check, action, value, reason)
            self.changes[check] = ch
            accepted.append(ch)
        if accepted or refused:
            log.event("rewrite", "constraints_changed", accepted=[c.to_dict() for c in accepted],
                      refused=refused, now_in_force=self.summary())
        return accepted


def strict_failure(c: Candidate, eff: Parsed, cfg: dict) -> Optional[str]:
    """Extra bar for a record that only passes because a check was changed."""
    a = cfg["agent"]
    if not eff.title:
        return "a relaxed match needs a title to check"
    sim = title_similarity(eff.title, c.title)
    if sim < a["relaxed_title_similarity"]:
        return f"title similarity {sim:.2f} below the relaxed-match bar {a['relaxed_title_similarity']}"
    if eff.first_author and c.authors and not surname_match(eff.first_author, c.authors[0], a["author_similarity"]):
        return f"first author {c.authors[0]!r} does not match {eff.first_author!r}"
    return None


def deviations(c: Candidate, original: Parsed, cfg: dict) -> list[str]:
    """How the record differs from the user's input, measured by code."""
    a = cfg["agent"]
    out = []
    if original.year and c.year and abs(original.year - c.year) > a["year_slack"]:
        d = c.year - original.year
        out.append(f"year cited {original.year}, record says {c.year} "
                   f"({abs(d)} year{'s' if abs(d) != 1 else ''} {'later' if d > 0 else 'earlier'})")
    if original.first_author and c.authors and \
            not surname_match(original.first_author, c.authors[0], a["author_similarity"]):
        out.append(f"first author cited {original.first_author}, record says {c.authors[0]}")
    if original.title and title_similarity(original.title, c.title) < a["filter_title_similarity"]:
        out.append(f'title cited "{original.title}", record title "{c.title}"')
    return out
