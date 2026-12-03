"""Dedupe step (code): group records that describe the same work.

Signals, strongest first:
  explicit  - a Crossref relation link, or an arXiv DOI pointer equal to a Crossref DOI
  exact     - same normalized title, same first author, enough shared authors
  probable  - fuzzy title above threshold, enough shared authors, years within slack
Never merges on title alone.

Choosing from a group: published beats preprint, then agent.duplicate_policy
(latest | earliest | ambiguous) across every remaining member, whatever the source.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from .records import Candidate, author_overlap, is_preprint, is_published, norm_text, surname_match, title_similarity
from .runlog import RunLog


@dataclass
class Group:
    members: list[Candidate]
    links: list[dict] = field(default_factory=list)   # why members were merged
    chosen: Optional[Candidate] = None
    choice_reason: str = ""
    warnings: list[str] = field(default_factory=list)

    @property
    def score(self) -> float:
        return max(m.score or 0.0 for m in self.members)

    @property
    def representative(self) -> Candidate:
        return self.chosen or max(self.members, key=lambda m: m.score or 0.0)

    def brief(self) -> dict:
        return {"chosen": self.chosen.brief() if self.chosen else None, "choice_reason": self.choice_reason,
                "members": [m.brief() for m in self.members], "links": self.links, "warnings": self.warnings}


def _link(a: Candidate, b: Candidate, cfg: dict) -> Optional[str]:
    ag = cfg["agent"]
    if a.id_type == "doi" and b.id_type == "doi":
        if b.identifier in a.related_dois or a.identifier in b.related_dois:
            return "explicit:crossref_relation"
    for x, y in ((a, b), (b, a)):
        if x.source == "arxiv" and x.arxiv_doi and y.id_type == "doi" and x.arxiv_doi == y.identifier:
            return "explicit:arxiv_doi"
    if not (a.authors and b.authors):
        return None
    overlap = author_overlap(a.authors, b.authors, ag["author_similarity"])
    if overlap < ag["dedupe_author_overlap"]:
        return None
    first_ok = surname_match(a.authors[0], b.authors[0], ag["author_similarity"])
    if first_ok and norm_text(a.title) and norm_text(a.title) == norm_text(b.title):
        return "exact:title_and_authors"
    years_ok = a.year is None or b.year is None or abs(a.year - b.year) <= ag["year_slack"]
    if years_ok and title_similarity(a.title, b.title) >= ag["dedupe_title_similarity"]:
        return "probable:fuzzy_title_and_authors"
    return None


def _date_key(c: Candidate) -> str:
    return c.date or ""


def choose(g: Group, cfg: dict) -> None:
    policy = cfg["agent"]["duplicate_policy"]
    published = [m for m in g.members if is_published(m, cfg)]
    pool = published or g.members
    if len(g.members) == 1:
        g.chosen, g.choice_reason = g.members[0], "single record"
    elif policy == "ambiguous" and len(pool) > 1:
        g.chosen, g.choice_reason = None, "duplicate_policy=ambiguous and several records remain"
    else:
        ordered = sorted(pool, key=_date_key)
        g.chosen = ordered[-1] if policy != "earliest" else ordered[0]
        g.choice_reason = ("published version preferred; " if published else "no published version; ") + \
            f"duplicate_policy={policy}"
    if g.chosen and len(g.members) > 1:
        others = [m for m in g.members if m is not g.chosen]
        older = [m for m in others if _date_key(m) < _date_key(g.chosen)]
        listed = ", ".join(f"{m.source}:{m.identifier} ({m.date or 'no date'})" for m in sorted(others, key=_date_key))
        g.warnings.append(f"{len(g.members)} records describe this work; returned {g.chosen.source}:"
                          f"{g.chosen.identifier} ({g.chosen.date or 'no date'}). Others: {listed}.")
        if older:
            g.warnings.append("Older duplicate dates: " + ", ".join(sorted({m.date or 'no date' for m in older})) + ".")
    if g.chosen and is_preprint(g.chosen, cfg):
        g.warnings.append("Returned a preprint: no published version of this work was among the search results.")


def group(cands: list[Candidate], cfg: dict, log: RunLog) -> list[Group]:
    n = len(cands)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    links: list[tuple[int, int, str]] = []
    for i in range(n):
        for j in range(i + 1, n):
            reason = _link(cands[i], cands[j], cfg)
            if reason:
                links.append((i, j, reason))
                parent[find(i)] = find(j)
    buckets: dict[int, list[int]] = {}
    for i in range(n):
        buckets.setdefault(find(i), []).append(i)
    groups = []
    for idx in buckets.values():
        g = Group(members=[cands[i] for i in idx])
        g.links = [{"a": cands[i].identifier, "b": cands[j].identifier, "signal": r}
                   for i, j, r in links if i in idx and j in idx]
        choose(g, cfg)
        groups.append(g)
    groups.sort(key=lambda g: g.score, reverse=True)
    log.event("dedupe", "dedupe_groups", records=n, groups=len(groups), detail=[g.brief() for g in groups])
    return groups
