"""Candidate records from either source, plus the text-matching helpers used by
filter, dedupe and scoring. All matching here is deterministic code."""
from __future__ import annotations

import re
import unicodedata
from dataclasses import asdict, dataclass, field
from difflib import SequenceMatcher
from typing import Any, Optional


@dataclass
class Candidate:
    source: str                     # "crossref" | "arxiv"
    identifier: str                 # DOI, or arXiv ID without version suffix
    id_type: str                    # "doi" | "arxiv"
    title: str
    authors: list[str]              # surnames, in order
    year: Optional[int]
    date: Optional[str]             # ISO "YYYY", "YYYY-MM" or "YYYY-MM-DD"
    record_type: str                # Crossref type, or "arxiv-preprint"
    venue: Optional[str] = None
    url: Optional[str] = None
    source_score: Optional[float] = None
    related_dois: list[str] = field(default_factory=list)   # Crossref relation links
    arxiv_doi: Optional[str] = None                          # arXiv's pointer to a published DOI
    journal_ref: Optional[str] = None
    version: Optional[str] = None
    score: Optional[float] = None   # our match score against the parsed input; None = not scored (not kept by the filter)
    linked_record: Optional["Candidate"] = field(default=None, repr=False)  # arXiv record that pointed here
    relaxed: list = field(default_factory=list)      # constraint changes this record needed to pass
    deviations: list = field(default_factory=list)   # how it differs from the user's input (code-measured)

    def key(self) -> str:
        return f"{self.id_type}:{self.identifier.lower()}"

    def brief(self) -> dict[str, Any]:
        b = {
            "source": self.source, "id": self.identifier, "id_type": self.id_type,
            "title": self.title, "authors": self.authors[:6], "year": self.year, "date": self.date,
            "type": self.record_type, "venue": self.venue,
        }
        if self.score is not None:   # only records the filter kept have a score; raw search results don't
            b["score"] = round(self.score, 3)
        if self.deviations:
            b["deviations"] = self.deviations
        if self.linked_record is not None:
            b["found_via_arxiv"] = self.linked_record.identifier
        return b

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def is_published(c: Candidate, cfg: dict) -> bool:
    return c.source == "crossref" and c.record_type in cfg["agent"]["published_types"]


def is_preprint(c: Candidate, cfg: dict) -> bool:
    return c.source == "arxiv" or c.record_type in cfg["agent"]["preprint_types"]


# ---- text helpers ------------------------------------------------------

def _ascii(s: str) -> str:
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()


def norm_text(s: Optional[str]) -> str:
    if not s:
        return ""
    s = _ascii(s).lower()
    s = re.sub(r"<[^>]+>", " ", s)          # Crossref titles can carry markup
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def norm_surname(s: Optional[str]) -> str:
    if not s:
        return ""
    return re.sub(r"[^a-z]", "", _ascii(s).lower())


def title_similarity(a: Optional[str], b: Optional[str]) -> float:
    na, nb = norm_text(a), norm_text(b)
    if not na or not nb:
        return 0.0
    ratio = SequenceMatcher(None, na, nb).ratio()
    # A truncated title ("deep residual learning") is a prefix of the full one.
    if len(na.split()) >= 3 and (nb.startswith(na) or na.startswith(nb)):
        ratio = max(ratio, 0.9)
    return ratio


def coverage(query: str, title: str) -> float:
    """Share of the candidate title's words that appear in a raw query (raw-input mode)."""
    qt, tt = set(norm_text(query).split()), norm_text(title).split()
    if not tt:
        return 0.0
    return sum(1 for w in tt if w in qt) / len(tt)


def surname_match(a: Optional[str], b: Optional[str], threshold: float) -> bool:
    na, nb = norm_surname(a), norm_surname(b)
    if not na or not nb:
        return False
    return na == nb or SequenceMatcher(None, na, nb).ratio() >= threshold


def author_overlap(a: list[str], b: list[str], threshold: float) -> float:
    if not a or not b:
        return 0.0
    short, long_ = (a, b) if len(a) <= len(b) else (b, a)
    hits = sum(1 for s in short if any(surname_match(s, t, threshold) for t in long_))
    return hits / len(short)


def year_of(date: Optional[str]) -> Optional[int]:
    if date and re.match(r"^\d{4}", date):
        return int(date[:4])
    return None
