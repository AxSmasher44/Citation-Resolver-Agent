"""Phase 2 feature: published-version lookup through arXiv.

Log evidence that argued for it (Phase 2 batch, 2026-12-03): the
`arxiv_doi_pointer` category failed 0 of 3, the worst category.
  c24 / c26: the arXiv search added au:ATLASCollaboration / au:Abbott and returned
             0 results; arXiv lists these papers' first author as a collaboration.
  c25:       the input named arXiv:1207.7235, but the ID was never used.
  all three: the arXiv records carry `arxiv:doi` pointing to the expected
             published DOI, which the agent never followed.

What it adds (all plain code, no extra model calls):
  1. arXiv IDs written in the input are fetched directly, before any search.
  2. A collaboration first author is left out of the arXiv query; if an arXiv
     search with a person's name returns nothing, it is retried by title only.
  3. For arXiv records that carry a DOI, the DOI is looked up in Crossref. A
     published record found this way is kept when its arXiv record matched the
     input, even if the published record lists a different first author (ATLAS
     papers list "Aad" first in Crossref but "The ATLAS Collaboration" on arXiv).
Switch: agent.arxiv_published_lookup (false = the Phase 2 "before" behaviour).
"""
from __future__ import annotations

from .filters import first_failing_rule
from .parse import Parsed
from .records import Candidate, is_published, title_similarity
from .runlog import RunLog

IDENTITY_RULES = {"first_author", "year", "title_similarity", "title_coverage"}


def follow_dois(arxiv_cands: list[Candidate], crossref, p: Parsed, cfg: dict, log: RunLog,
                sources_searched: list[str]) -> list[Candidate]:
    """Look up in Crossref the published DOI that arXiv records point to (best title match first)."""
    limit = cfg["agent"]["max_doi_lookups"]
    with_doi = [c for c in arxiv_cands if c.arxiv_doi]
    if p.title:
        with_doi.sort(key=lambda c: title_similarity(p.title, c.title), reverse=True)
    pubs: list[Candidate] = []
    for i, c in enumerate(with_doi):
        if i >= limit:
            log.event("search", "doi_lookup_skipped", arxiv=c.identifier, doi=c.arxiv_doi,
                      reason=f"agent.max_doi_lookups = {limit} reached")
            continue
        pub = crossref.lookup_doi(c.arxiv_doi, log)
        sources_searched.append("crossref-doi")
        if pub is None:
            log.event("search", "arxiv_doi_followed", arxiv=c.identifier, doi=c.arxiv_doi, found=False)
            continue
        pub.linked_record = c
        log.event("search", "arxiv_doi_followed", arxiv=c.identifier, doi=c.arxiv_doi, found=True,
                  record_type=pub.record_type, published=is_published(pub, cfg))
        pubs.append(pub)
    return pubs


def keep_linked(pubs: list[Candidate], kept_pubs: list[Candidate], kept_arxiv: list[Candidate],
                p: Parsed, cfg: dict, log: RunLog) -> list[Candidate]:
    """Published records the filter dropped, kept anyway because the arXiv record that
    points to them matched the input. Only identity checks can be overridden this way:
    a wrong record type or a fragment DOI is never kept, and the two titles must agree."""
    kept_ids = {c.key() for c in kept_pubs}
    arxiv_ok = {c.key() for c in kept_arxiv}
    out = []
    for pub in pubs:
        src = pub.linked_record
        if pub.key() in kept_ids or src is None or src.key() not in arxiv_ok:
            continue
        if not is_published(pub, cfg):
            continue
        fail = first_failing_rule(pub, p, cfg)
        if fail is None or fail[0] not in IDENTITY_RULES:
            continue
        sim = title_similarity(pub.title, src.title)
        if sim < cfg["agent"]["relaxed_title_similarity"]:
            log.event("filter", "filter_drop", source="crossref-doi", rule="linked_title_mismatch",
                      detail=f"published title differs from its arXiv record (similarity {sim:.2f})",
                      candidate=pub.brief())
            continue
        pub.score = src.score
        log.event("filter", "filter_keep_linked", arxiv=src.identifier, failed_on_input=fail[0],
                  detail=fail[1], candidate=pub.brief())
        out.append(pub)
    return out
