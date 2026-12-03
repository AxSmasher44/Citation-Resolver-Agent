"""Parsers run against real responses saved from Crossref and arXiv."""
from conftest import load_fixture

from resolver.sources import SourceQuery
from resolver.sources.arxiv import build_search_query, parse_feed
from resolver.sources.crossref import CrossrefClient, parse_items


def test_crossref_attention_reposts():
    cands = parse_items(load_fixture("crossref_attention.json")["message"]["items"])
    assert len(cands) == 5
    assert all(c.record_type == "posted-content" for c in cands)
    assert all(c.authors[0] == "Vaswani" for c in cands)
    assert any(c.related_dois for c in cands)           # Crossref relation links are read
    assert all(c.year == 2025 for c in cands)


def test_unscored_results_log_no_score():
    """Raw search results are not scored yet; logging 'score: 0.0' for them read as a real zero."""
    c = parse_items(load_fixture("crossref_resnet.json")["message"]["items"])[0]
    assert c.score is None and "score" not in c.brief()
    c.score = 0.94
    assert c.brief()["score"] == 0.94


def test_crossref_resnet():
    c = parse_items(load_fixture("crossref_resnet.json")["message"]["items"])[0]
    assert c.identifier == "10.1109/cvpr.2016.90"
    assert c.record_type == "proceedings-article" and c.year == 2016 and c.date == "2016-06"


def test_arxiv_attention():
    c = parse_feed(load_fixture("arxiv_attention.xml"))[0]
    assert c.identifier == "1706.03762" and c.version == "v7"
    assert c.date == "2017-06-12" and c.year == 2017 and "Vaswani" in c.authors
    assert c.arxiv_doi is None


def test_arxiv_doi_pointer():
    c = parse_feed(load_fixture("arxiv_higgs.xml"))[0]
    assert c.arxiv_doi == "10.1016/j.physletb.2012.08.020"
    assert c.journal_ref


def test_arxiv_query_builder():
    q = build_search_query(SourceQuery(title="Attention is all you need!", first_author="Vaswani"))
    assert q == 'all:"attention is all you need" AND au:Vaswani'
    assert build_search_query(SourceQuery()) is None


def test_crossref_params_send_no_contact_email(cfg):
    p = CrossrefClient(cfg, limiter=None, http=object()).build_params(
        SourceQuery(title="deep residual learning", first_author="He", year=2016))
    assert p["query.bibliographic"] == "deep residual learning 2016"
    assert p["query.author"] == "He" and "mailto" not in p


def test_crossref_limiter_is_public_pool(cfg):
    from resolver.sources.crossref import make_limiter
    lim = make_limiter(cfg)
    assert lim.rps == 1 and lim._sem is not None
