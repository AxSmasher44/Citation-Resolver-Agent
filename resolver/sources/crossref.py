"""Crossref REST API client (https://api.crossref.org/works).

Uses query.bibliographic and query.author only. Year and type are checked in
code by the filter step, not by API filters, so every dropped record is logged.
"""
from __future__ import annotations

import time
from typing import Any, Optional
from urllib.parse import quote

import httpx

from ..ratelimit import Limiter
from ..records import Candidate
from ..runlog import RunLog
from . import SourceQuery, limited_get

SELECT = "DOI,title,author,issued,type,container-title,relation,score,URL"


def bibliographic_text(q: SourceQuery) -> str:
    """The text sent as query.bibliographic (the author goes separately as query.author)."""
    return " ".join(x for x in [q.title, q.venue, str(q.year) if q.year else None, q.free_text] if x)


def make_limiter(cfg: dict, **kw) -> Limiter:
    """Crossref public pool only (no contact email is ever sent)."""
    lim = cfg["crossref"]["limits"]
    return Limiter("crossref", rps=lim["requests_per_second"], concurrency=lim["concurrency"], **kw)


class CrossrefClient:
    name = "crossref"

    def __init__(self, cfg: dict, limiter: Limiter, http: Optional[httpx.Client] = None, sleep=time.sleep):
        self.cfg = cfg
        self.c = cfg["crossref"]
        self.limiter = limiter
        self.sleep = sleep
        self.http = http or httpx.Client(timeout=self.c["timeout_seconds"],
                                         headers={"User-Agent": self.c["user_agent"]})

    def build_params(self, q: SourceQuery) -> dict[str, Any]:
        biblio = bibliographic_text(q)
        params: dict[str, Any] = {"rows": self.c["rows"], "select": SELECT}
        if biblio:
            params["query.bibliographic"] = biblio
        if q.first_author:
            params["query.author"] = q.first_author
        return params

    def search(self, q: SourceQuery, log: RunLog) -> list[Candidate]:
        params = self.build_params(q)
        t0 = time.perf_counter()
        log.counts["tool_calls"] += 1
        try:
            resp = limited_get(http=self.http, url=self.c["base_url"], params=params, limiter=self.limiter,
                               retry_cfg=self.cfg["retry"], log=log, tool=self.name, sleep=self.sleep)
        except Exception as exc:
            log.event("search", "tool_call", tool=self.name, input=params,
                      ok=False, error=repr(exc), latency_seconds=round(time.perf_counter() - t0, 3))
            raise
        items = resp.json().get("message", {}).get("items", [])
        cands = parse_items(items)
        log.event("search", "tool_call", tool=self.name, input=params, ok=True,
                  http_status=resp.status_code, latency_seconds=round(time.perf_counter() - t0, 3),
                  output=[c.brief() | {"related_dois": c.related_dois[:10]} for c in cands])
        return cands

    def lookup_doi(self, doi: str, log: RunLog) -> Optional[Candidate]:
        """Fetch one record by DOI (GET /works/{doi}). A 404 means Crossref has no such DOI."""
        url = f"{self.c['base_url']}/{quote(doi, safe='/')}"
        t0 = time.perf_counter()
        log.counts["tool_calls"] += 1
        try:
            resp = limited_get(http=self.http, url=url, params={}, limiter=self.limiter,
                               retry_cfg=self.cfg["retry"], log=log, tool=self.name, sleep=self.sleep)
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 404:
                log.event("search", "tool_call", tool=self.name, input={"doi": doi}, ok=True, http_status=404,
                          latency_seconds=round(time.perf_counter() - t0, 3), output=[])
                return None
            log.event("search", "tool_call", tool=self.name, input={"doi": doi}, ok=False, error=repr(exc),
                      latency_seconds=round(time.perf_counter() - t0, 3))
            raise
        except Exception as exc:
            log.event("search", "tool_call", tool=self.name, input={"doi": doi}, ok=False, error=repr(exc),
                      latency_seconds=round(time.perf_counter() - t0, 3))
            raise
        cands = parse_items([resp.json().get("message", {})])
        log.event("search", "tool_call", tool=self.name, input={"doi": doi}, ok=True, http_status=resp.status_code,
                  latency_seconds=round(time.perf_counter() - t0, 3), output=[c.brief() for c in cands])
        return cands[0] if cands else None

    def close(self) -> None:
        self.http.close()


def _date(issued: Optional[dict]) -> tuple[Optional[int], Optional[str]]:
    parts = ((issued or {}).get("date-parts") or [[None]])[0]
    if not parts or parts[0] is None:
        return None, None
    y = int(parts[0])
    iso = f"{y:04d}" + "".join(f"-{int(p):02d}" for p in parts[1:3] if p is not None)
    return y, iso


def parse_items(items: list[dict]) -> list[Candidate]:
    out = []
    for it in items:
        doi = it.get("DOI")
        if not doi:
            continue
        year, date = _date(it.get("issued"))
        authors = [a.get("family") or a.get("name") or "" for a in it.get("author", [])]
        related = []
        for links in (it.get("relation") or {}).values():
            for link in links:
                if link.get("id-type") == "doi" and link.get("id"):
                    related.append(link["id"].lower())
        out.append(Candidate(
            source="crossref", identifier=doi.lower(), id_type="doi",
            title=((it.get("title") or [""])[0] or "").strip(),
            authors=[a for a in authors if a], year=year, date=date,
            record_type=it.get("type") or "unknown",
            venue=((it.get("container-title") or [None])[0]),
            url=it.get("URL"), source_score=it.get("score"), related_dois=related,
        ))
    return out
