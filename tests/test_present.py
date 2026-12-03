"""Readable terminal output: the answer first, no JSON, no local paths."""
from resolver.present import format_result

RESOLVED = {
    "run_id": "c20-x", "status": "resolved", "identifier": "10.65215/r5bs2d54", "id_type": "doi",
    "source": "crossref", "title": "Attention Is All You Need",
    "authors": ["Vaswani", "Shazeer", "Parmar", "Uszkoreit", "Jones"], "year": 2025, "date": "2025-11-13",
    "record_type": "posted-content", "is_preprint": True, "url": "https://doi.org/10.65215/r5bs2d54",
    "score": 1.0, "decided_by": "code", "confidence": None, "used_context": False,
    "warnings": ["7 records describe this work; returned crossref:10.65215/r5bs2d54 (2025-11-13). Others: ...",
                 "Older duplicate dates: 2025-08-23.",
                 "Returned a preprint: no published version of this work was among the search results.",
                 "Input was corrected while parsing: vasvani -> Vaswani; attention -> Attention"],
    "duplicates": [{"id": "10.65215/ysbyhc05", "date": "2025-08-23"}, {"id": "10.65215/nxvz2v36", "date": "2025-08-23"}],
    "parsed": {"corrections": ["vasvani -> Vaswani", "attention -> Attention"]},
    "elapsed_seconds": 41.226, "tokens": {"total": 294}, "counts": {}, "log_file": "/Users/someone/runs/c20-x.jsonl",
}


def test_resolved_shows_answer_and_drops_debug_fields():
    text = format_result(RESOLVED)
    lines = text.splitlines()
    assert lines[0] == "Found: DOI 10.65215/r5bs2d54"
    assert "Vaswani, Shazeer, Parmar, Uszkoreit et al. (2025)" in text
    assert "Posted content, from Crossref" in text
    assert "Preprint: no published version" in text
    assert "3 records describe this work; returned the newest (older ones: 2025-08-23)." in text
    assert "vasvani -> Vaswani" in text and "attention -> Attention" not in text
    assert "Run: 41.2 s, 294 tokens" in text and "python -m resolver.show c20-x" in text
    for hidden in ("{", "score", "used_context", "/Users/", "decided_by", "Others:"):
        assert hidden not in text


def test_model_confidence_shown_only_when_model_decided():
    assert "Confidence: high (model)" in format_result(RESOLVED | {"decided_by": "model", "confidence": "high"})
    assert "Confidence" not in format_result(RESOLVED)


def test_arxiv_and_entities():
    o = RESOLVED | {"id_type": "arxiv", "identifier": "1312.6114", "source": "arxiv",
                    "record_type": "arxiv-preprint", "title": "A &amp;amp; B <i>c</i>", "duplicates": [], "warnings": []}
    text = format_result(o)
    assert text.startswith("Found: arXiv 1312.6114")
    assert "arXiv preprint, from arXiv" in text and "A & B c" in text


def test_not_found_and_ambiguous():
    nf = format_result({"run_id": "c27", "status": "not_found", "reason": "no candidates survived the filter",
                        "closest": [], "rewrites_used": 3, "sources_searched": ["crossref"] * 4 + ["arxiv"],
                        "elapsed_seconds": 26.7, "tokens": {"total": 1874}})
    assert nf.splitlines()[0] == "Not found."
    assert "Searched Crossref 4 times and arXiv once, 3 query rewrites" in nf
    amb = format_result({"status": "ambiguous", "reason": "r", "run_id": "c25",
                         "closest": [{"id_type": "doi", "id": "10.1/a", "title": "T", "year": 2012}] * 5,
                         "sources_searched": ["crossref"], "rewrites_used": 0, "elapsed_seconds": 1, "tokens": {}})
    assert amb.startswith("Can't tell which paper this is.")
    assert amb.count("- DOI 10.1/a: T (2012)") == 3 and "no model calls" in amb


def test_baseline_and_error():
    b = format_result({"status": "resolved", "baseline": "A", "identifier": "10.1/x", "id_type": "doi",
                       "source": "crossref", "title": "T", "year": 2016, "record_type": "proceedings-article",
                       "elapsed_seconds": 1.2, "tokens": {"total": 0}, "log_file": "/x/runs/baselineA-c01.jsonl"})
    assert b.startswith("(script-only baseline A, no model)\nFound: DOI 10.1/x")
    assert "python -m resolver.show baselineA-c01" in b and "/x/runs" not in b
    assert format_result({"status": "error", "error": "boom", "run_id": "r"}).startswith("Error: boom")
