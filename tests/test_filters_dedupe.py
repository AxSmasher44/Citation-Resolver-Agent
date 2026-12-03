from conftest import events, load_fixture

from resolver import dedupe, filters
from resolver.parse import Parsed
from resolver.records import Candidate
from resolver.sources.arxiv import parse_feed
from resolver.sources.crossref import parse_items


def cand(**kw):
    base = dict(source="crossref", identifier="10.1/x", id_type="doi", title="Some Title Here", authors=["Smith"],
                year=2020, date="2020", record_type="journal-article")
    return Candidate(**(base | kw))


def parsed(**kw):
    return Parsed(raw=kw.pop("raw", "x"), parsed_by="model", **kw)


def test_filter_rules_and_logging(cfg, log):
    p = parsed(title="Some Title Here", first_author="Smith", year=2020)
    cands = [
        cand(identifier="10.1/fig-2"),
        cand(identifier="10.1/a", record_type="book-chapter"),
        cand(identifier="10.1/b", year=2012),
        cand(identifier="10.1/c", authors=["Jones"]),
        cand(identifier="10.1/d", title="Totally different words"),
        cand(identifier="10.1/ok"),
    ]
    kept = filters.apply(cands, p, cfg, log, "crossref")
    assert [c.identifier for c in kept] == ["10.1/ok"]
    rules = [e["data"]["rule"] for e in events(log) if e["event"] == "filter_drop"]
    assert rules == ["fragment_doi", "record_type", "year", "first_author", "title_similarity"]


def test_misspelled_author_still_matches(cfg, log):
    p = parsed(title="Attention Is All You Need", first_author="Vasvani")
    kept = filters.apply([cand(title="Attention Is All You Need", authors=["Vaswani"])], p, cfg, log, "crossref")
    assert kept


def _attention_pool(cfg, log):
    p = parsed(title="attention is all you need", first_author="Vaswani")
    cr = parse_items(load_fixture("crossref_attention.json")["message"]["items"])
    ax = parse_feed(load_fixture("arxiv_attention.xml"))
    return filters.apply(cr + ax, p, cfg, log, "both")


def test_dedupe_groups_reposts_and_arxiv_latest(cfg, log):
    groups = dedupe.group(_attention_pool(cfg, log), cfg, log)
    assert len(groups) == 1
    g = groups[0]
    assert len(g.members) == 6
    assert g.chosen.source == "crossref" and g.chosen.year == 2025       # "latest" across both sources
    assert any("2017-06-12" in w for w in g.warnings)                    # older date named
    assert any("preprint" in w.lower() for w in g.warnings)
    assert any(l["signal"].startswith("explicit") for l in g.links)


def test_dedupe_earliest_picks_arxiv_original(cfg, log):
    cfg["agent"]["duplicate_policy"] = "earliest"
    g = dedupe.group(_attention_pool(cfg, log), cfg, log)[0]
    assert g.chosen.source == "arxiv" and g.chosen.identifier == "1706.03762"


def test_published_beats_newer_preprint(cfg, log):
    pub = cand(identifier="10.1/pub", title="A Paper", authors=["Lee", "Kim"], year=2019, date="2019")
    pre = cand(identifier="10.1/pre", title="A Paper", authors=["Lee", "Kim"], year=2021, date="2021",
               record_type="posted-content")
    g = dedupe.group([pub, pre], cfg, log)[0]
    assert g.chosen.identifier == "10.1/pub"


def test_same_title_different_authors_not_merged(cfg, log):
    a = cand(identifier="10.1/a", title="Attention Is All You Need", authors=["Vaswani", "Shazeer"])
    b = cand(identifier="10.1/b", title="Attention Is All You Need", authors=["Canale"])
    assert len(dedupe.group([a, b], cfg, log)) == 2


def test_ambiguous_policy(cfg, log):
    cfg["agent"]["duplicate_policy"] = "ambiguous"
    a = cand(identifier="10.1/a", title="T One", authors=["X"], record_type="posted-content", date="2020")
    b = cand(identifier="10.1/b", title="T One", authors=["X"], record_type="posted-content", date="2021")
    assert dedupe.group([a, b], cfg, log)[0].chosen is None
