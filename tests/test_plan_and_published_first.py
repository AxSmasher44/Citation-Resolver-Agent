"""Per-input plan in the log, and published-over-preprint across sources (check arXiv
before answering with a Crossref preprint). Scripted model, saved real responses."""
import json

from conftest import load_fixture

from resolver import show
from resolver.agent import Agent
from resolver.records import Candidate
from resolver.sources.arxiv import parse_feed
from resolver.sources.crossref import parse_items
from test_agent import INPUT, PARSE_ATT, FakeModel
from test_published import FakeArxiv, FakeCrossref


def events(out):
    return [json.loads(l) for l in open(out["log_file"])]


def test_c20_preprint_triggers_arxiv_check_and_latest_still_applies(cfg, tmp_path):
    crossref = FakeCrossref([parse_items(load_fixture("crossref_attention.json")["message"]["items"])])
    arxiv = FakeArxiv([parse_feed(load_fixture("arxiv_attention.xml"))])
    out = Agent(cfg, model=FakeModel({"parse": [PARSE_ATT]}), crossref=crossref, arxiv=arxiv,
                log_dir=tmp_path / "runs").resolve(INPUT, "c20")
    ev = events(out)
    assert [e["event"] for e in ev if e["event"].startswith("published_check")] == ["published_check",
                                                                                     "published_check_result"]
    assert out["sources_searched"] == ["crossref", "arxiv"]
    # no published version exists in either source (checked live 2026-12-03), so the preprint stays,
    # and duplicate_policy=latest picks the 2025 repost over the 2017 arXiv record, with a warning
    assert out["is_preprint"] and out["identifier"] == "10.65215/r5bs2d54"
    assert "1706.03762" in [d["id"] for d in out["duplicates"]]
    assert any("2017-06-12" in w for w in out["warnings"])


def test_preprint_replaced_by_published_version_found_through_arxiv(cfg, tmp_path):
    pre = Candidate("crossref", "10.9999/pre", "doi", "A Study of Things", ["Lee", "Kim"], 2020, "2020",
                    "posted-content")
    ax = Candidate("arxiv", "2001.00001", "arxiv", "A Study of Things", ["Lee", "Kim"], 2020, "2020-01-01",
                   "arxiv-preprint", arxiv_doi="10.9999/pub")
    pub = Candidate("crossref", "10.9999/pub", "doi", "A Study of Things", ["Lee", "Kim"], 2021, "2021",
                    "journal-article")
    crossref = FakeCrossref([[pre]])
    crossref.lookup_doi = lambda doi, log: pub if doi == "10.9999/pub" else None
    parse = {"topic": "", "title": "A Study of Things", "first_author": "Lee", "authors": ["Lee"], "venue": "",
             "year": "", "corrections": [], "uncertain": []}
    out = Agent(cfg, model=FakeModel({"parse": [parse]}), crossref=crossref, arxiv=FakeArxiv([[ax]]),
                log_dir=tmp_path / "runs").resolve("Lee, Kim. A study of things", "pubfirst")
    assert out["identifier"] == "10.9999/pub" and not out["is_preprint"]
    res = [e for e in events(out) if e["event"] == "published_check_result"]
    assert res and res[0]["data"]["found_published"] is True


def test_published_answer_needs_no_arxiv_check(cfg, tmp_path):
    rec = parse_items(load_fixture("crossref_resnet.json")["message"]["items"])[:1]
    parse = {"topic": "", "title": "Deep residual learning for image recognition", "first_author": "He",
             "authors": ["He"], "venue": "CVPR", "year": "2016", "corrections": [], "uncertain": []}
    arxiv = FakeArxiv([[]])
    out = Agent(cfg, model=FakeModel({"parse": [parse]}), crossref=FakeCrossref([rec]), arxiv=arxiv,
                log_dir=tmp_path / "runs").resolve("He et al. Deep residual learning for image recognition", "r")
    assert out["identifier"] == "10.1109/cvpr.2016.90" and out["sources_searched"] == ["crossref"]
    assert arxiv.calls == []


def test_plan_for_input_is_specific_and_shown(cfg, tmp_path):
    crossref = FakeCrossref([parse_items(load_fixture("crossref_attention.json")["message"]["items"])])
    out = Agent(cfg, model=FakeModel({"parse": [PARSE_ATT]}), crossref=crossref, arxiv=FakeArxiv([[]]),
                log_dir=tmp_path / "runs").resolve(INPUT, "plan")
    ev = events(out)
    order = [e["event"] for e in ev]
    assert order.index("parse_output") < order.index("plan_for_input") < order.index("tool_call")
    steps = [e for e in ev if e["event"] == "plan_for_input"][0]["data"]["steps"]
    assert steps[0] == 'search Crossref for "attention is all you need", author "Vaswani"'
    assert any("first author Vaswani" in s for s in steps)
    assert any('`all:"attention is all you need" AND au:Vaswani`' in s for s in steps)
    text = "\n".join(show.render(ev))
    assert "Plan for this input:" in text and "General approach" not in text


def test_arxiv_id_appears_first_in_plan(cfg, tmp_path):
    from resolver.agent import input_plan
    from resolver.parse import Parsed
    from resolver.sources import SourceQuery
    p = Parsed(raw="arXiv:1207.7235 CMS", parsed_by="model", year=2012, venue="arXiv")
    steps = input_plan(p, SourceQuery(year=2012, venue="arXiv"), ["1207.7235"], cfg, True)
    assert steps[0].startswith("fetch arXiv record(s) 1207.7235 by ID")


def test_old_logs_keep_their_general_plan(tmp_path):
    ev = [{"ts": "2026-12-03T06:00:00+00:00", "run_id": "old", "seq": 1, "step": "run", "event": "run_start",
           "data": {"input": "x"}},
          {"ts": "2026-12-03T06:00:00+00:00", "run_id": "old", "seq": 2, "step": "run", "event": "plan",
           "data": {"steps": ["parse", "search"]}}]
    text = "\n".join(show.render(ev))
    assert "Plan:" in text and "1. parse" in text
