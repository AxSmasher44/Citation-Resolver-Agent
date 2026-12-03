"""arXiv API client (https://export.arxiv.org/api/query, Atom XML).

Terms of use: at most one request every three seconds, single connection.
Query forms verified live: fielded `au:` and `all:"phrase"` searches, combined with AND.
"""
from __future__ import annotations

import re
import time
import xml.etree.ElementTree as ET
from typing import Optional

import httpx

from ..ratelimit import Limiter
from ..records import Candidate, norm_text
from ..runlog import RunLog
from . import SourceQuery, limited_get

NS = {"a": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}
STOP = {"a", "an", "the", "of", "and", "or", "for", "in", "on", "to", "with", "is", "are", "at", "by", "from"}


def make_limiter(cfg: dict, **kw) -> Limiter:
    a = cfg["arxiv"]
    return Limiter("arxiv", min_interval=a["min_interval_seconds"], concurrency=a["concurrency"], **kw)


COLLAB = re.compile(r"\b(collaboration|consortium|collaborations|team|group|project)\b", re.I)
# New-style arXiv IDs (YYMM.NNNN or YYMM.NNNNN, optional version), not inside a DOI or a longer number.
NEW_ID = re.compile(r"(?<![\w./-])(\d{2}(?:0[1-9]|1[0-2])\.\d{4,5})(?:v\d+)?(?![\w./])")
# Old-style IDs (e.g. hep-th/9901001) only when written with an arXiv: prefix, to avoid false matches.
OLD_ID = re.compile(r"arxiv:\s*([a-z][a-z\-]*(?:\.[A-Z]{2})?/\d{7})(?:v\d+)?", re.I)


def is_collaboration(name: Optional[str]) -> bool:
    return bool(name and COLLAB.search(name))


def author_key(name: str) -> str:
    """Surname for a person, or the full name for a collaboration ("The ATLAS Collaboration"
    -> "ATLAS Collaboration"), so it can be compared with a parsed first author."""
    name = re.sub(r"\s+", " ", name).strip()
    if not name:
        return ""
    if is_collaboration(name):
        return re.sub(r"^the\s+", "", name, flags=re.I)
    return name.split()[-1]


def find_ids(text: str) -> list[str]:
    """arXiv IDs written in the input, without version suffix, in order, de-duplicated."""
    found = [m.group(1) for m in OLD_ID.finditer(text)] + [m.group(1) for m in NEW_ID.finditer(text)]
    out: list[str] = []
    for i in found:
        if i not in out:
            out.append(i)
    return out


def build_search_query(q: SourceQuery, use_author: bool = True, collab_aware: bool = True) -> Optional[str]:
    """collab_aware=False reproduces the pre-feature query (a collaboration name is sent as au:)."""
    parts = []
    if q.title:
        t = norm_text(q.title)
        if t:
            parts.append(f'all:"{t}"')
    if q.first_author and use_author and not (collab_aware and is_collaboration(q.first_author)):
        s = re.sub(r"[^A-Za-z\-]", "", q.first_author)
        if s:
            parts.append(f"au:{s}")
    if not q.title and (q.free_text or q.venue):
        # TO MEASURE: free-text form is untested against arXiv. Use up to 6 content words.
        words = [w for w in norm_text(" ".join(x for x in [q.free_text, q.venue] if x)).split() if w not in STOP]
        parts.extend(f"all:{w}" for w in words[:6])
    return " AND ".join(parts) if parts else None


class ArxivClient:
    name = "arxiv"

    def __init__(self, cfg: dict, limiter: Limiter, http: Optional[httpx.Client] = None, sleep=time.sleep):
        self.cfg = cfg
        self.c = cfg["arxiv"]
        self.limiter = limiter
        self.sleep = sleep
        self.http = http or httpx.Client(timeout=self.c["timeout_seconds"], follow_redirects=True,
                                         headers={"User-Agent": cfg["crossref"]["user_agent"]})

    def _feature_on(self) -> bool:
        return bool(self.cfg["agent"].get("arxiv_published_lookup", False))

    def search(self, q: SourceQuery, log: RunLog, use_author: bool = True) -> list[Candidate]:
        sq = build_search_query(q, use_author, collab_aware=self._feature_on())
        if not sq:
            log.event("search", "tool_skipped", tool=self.name, reason="query has no usable fields", input=q.to_dict())
            return []
        return self._get({"search_query": sq, "max_results": self.c["max_results"]}, log)

    def lookup_ids(self, ids: list[str], log: RunLog) -> list[Candidate]:
        """Fetch arXiv records by ID (arXiv API id_list). Unknown IDs return no entry."""
        return self._get({"id_list": ",".join(ids), "max_results": len(ids)}, log)

    def _get(self, params: dict, log: RunLog) -> list[Candidate]:
        t0 = time.perf_counter()
        log.counts["tool_calls"] += 1
        try:
            resp = limited_get(http=self.http, url=self.c["base_url"], params=params, limiter=self.limiter,
                               retry_cfg=self.cfg["retry"], log=log, tool=self.name, sleep=self.sleep)
        except Exception as exc:
            log.event("search", "tool_call", tool=self.name, input=params, ok=False, error=repr(exc),
                      latency_seconds=round(time.perf_counter() - t0, 3))
            raise
        cands = parse_feed(resp.text, collab_aware=self._feature_on())
        log.event("search", "tool_call", tool=self.name, input=params, ok=True, http_status=resp.status_code,
                  latency_seconds=round(time.perf_counter() - t0, 3),
                  output=[c.brief() | {"arxiv_doi": c.arxiv_doi, "journal_ref": c.journal_ref} for c in cands])
        return cands

    def close(self) -> None:
        self.http.close()


def _text(el: Optional[ET.Element]) -> Optional[str]:
    if el is None or el.text is None:
        return None
    return re.sub(r"\s+", " ", el.text).strip() or None


def parse_feed(xml_text: str, collab_aware: bool = True) -> list[Candidate]:
    """collab_aware=False reproduces the pre-feature author parsing (last word of every name,
    so "The ATLAS Collaboration" became "Collaboration")."""
    key = author_key if collab_aware else (lambda n: n.split()[-1] if n.split() else "")
    if not xml_text.strip():
        return []
    root = ET.fromstring(xml_text)
    out = []
    for e in root.findall("a:entry", NS):
        raw_id = _text(e.find("a:id", NS)) or ""
        if "/abs/" not in raw_id:
            continue  # arXiv reports query errors as a pseudo-entry
        full = raw_id.split("/abs/", 1)[1]
        m = re.match(r"^(.*?)(v\d+)?$", full)
        ident, version = m.group(1), m.group(2)
        published = _text(e.find("a:published", NS))
        date = published[:10] if published else None
        names = [key(_text(a.find("a:name", NS)) or "") for a in e.findall("a:author", NS)]
        out.append(Candidate(
            source="arxiv", identifier=ident, id_type="arxiv",
            title=_text(e.find("a:title", NS)) or "",
            authors=[n for n in names if n], year=int(date[:4]) if date else None, date=date,
            record_type="arxiv-preprint", url=f"https://arxiv.org/abs/{ident}",
            arxiv_doi=(_text(e.find("arxiv:doi", NS)) or "").lower() or None,
            journal_ref=_text(e.find("arxiv:journal_ref", NS)), version=version,
        ))
    return out
