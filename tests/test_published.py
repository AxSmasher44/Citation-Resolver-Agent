"""Phase 2 feature: published-version lookup through arXiv.

Replays c24, c25 and c26 with the Crossref search results recorded in the Phase 2
batch logs, plus real arXiv and Crossref responses saved on 2026-12-03
(tests/fixtures/arxiv_*_title.xml, arxiv_id_1207.7235.xml, crossref_doi_*.json).
The model is scripted; nothing calls an API.
"""
import json
from pathlib import Path

import httpx
import pytest

from resolver.agent import Agent
from resolver.present import format_result
from resolver.ratelimit import Limiter
from resolver.runlog import RunLog
from resolver.sources import SourceQuery
from resolver.sources.arxiv import author_key, build_search_query, find_ids, is_collaboration, parse_feed
from resolver.sources.crossref import CrossrefClient, parse_items
from test_relax import LOGGED, ScriptedModel, cands, rewrite

FIX = Path(__file__).parent / "fixtures"


def doi_fixture(doi):
    """Saved Crossref record for a DOI, or None. Only the three expected DOIs were saved;
    other DOIs in the arXiv results (unrelated papers) are treated as not in Crossref."""
    name = "crossref_doi_" + doi.replace("/", "_").replace(".", "_") + ".json"
    path = next((p for p in FIX.glob("crossref_doi_*.json") if p.name.lower() == name.lower()), None)
    return json.loads(path.read_text())["message"] if path else None


class FakeCrossref:
    def __init__(self, searches):
        self.searches, self.dois = list(searches), []

    def search(self, q, log):
        out = self.searches.pop(0) if self.searches else []
        log.event("search", "tool_call", tool="crossref", input=q.to_dict(), output=[c.brief() for c in out])
        return out

    def lookup_doi(self, doi, log):
        self.dois.append(doi)
        rec = doi_fixture(doi)
        found = parse_items([rec]) if rec else []
        log.event("search", "tool_call", tool="crossref", input={"doi": doi}, output=[c.brief() for c in found])
        return found[0] if found else None


class FakeArxiv:
    def __init__(self, searches=(), ids=None):
        self.searches, self.ids, self.calls = list(searches), ids, []

    def search(self, q, log, use_author=True):
        self.calls.append(("search", build_search_query(q, use_author)))
        out = self.searches.pop(0) if self.searches else []
        log.event("search", "tool_call", tool="arxiv", input={"search_query": build_search_query(q, use_author)},
                  output=[c.brief() for c in out])
        return out

    def lookup_ids(self, ids, log):
        self.calls.append(("ids", ids))
        out = self.ids or []
        log.event("search", "tool_call", tool="arxiv", input={"id_list": ids}, output=[c.brief() for c in out])
        return out


def feed(name):
    return parse_feed((FIX / name).read_text())


def no_change_rewrites(case):
    return [rewrite(q, []) for q in LOGGED[case]["rewrite_queries"]]


def run(cfg, tmp_path, case, arxiv, feature=True):
    cfg["agent"]["arxiv_published_lookup"] = feature
    r = LOGGED[case]
    model = ScriptedModel(r["parsed"], no_change_rewrites(case) + [rewrite({"free_text": "z"}, [])] * 3)
    crossref = FakeCrossref([cands(x) for x in r["crossref_results"]])
    out = Agent(cfg, model=model, crossref=crossref, arxiv=arxiv, log_dir=tmp_path / "runs").resolve(r["input"], case)
    return out, crossref, [json.loads(l) for l in open(out["log_file"])]


def test_c24_collaboration_author_left_out_and_doi_followed(cfg, tmp_path):
    arxiv = FakeArxiv([feed("arxiv_atlas_title.xml")])
    out, crossref, ev = run(cfg, tmp_path, "c24-higgs-atlas", arxiv)
    assert "au:" not in arxiv.calls[0][1]                                   # collaboration not sent as au:
    assert "10.1016/j.physletb.2012.08.020" in crossref.dois
    assert out["status"] == "resolved" and out["identifier"] == "10.1016/j.physletb.2012.08.020"
    assert out["record_type"] == "journal-article" and out["found_via_arxiv"] == "1207.7214"
    assert any(e["event"] == "filter_keep_linked" for e in ev)              # Crossref lists Aad first, not ATLAS
    assert "Published version, found through arXiv 1207.7214" in format_result(out)


def test_c26_title_only_retry_and_doi_followed(cfg, tmp_path):
    arxiv = FakeArxiv([[], feed("arxiv_ligo_title.xml")])
    out, crossref, ev = run(cfg, tmp_path, "c26-ligo", arxiv)
    assert [c[1] for c in arxiv.calls] == [
        'all:"observation of gravitational waves from a binary black hole merger" AND au:Abbott',
        'all:"observation of gravitational waves from a binary black hole merger"']
    assert any(e["event"] == "arxiv_title_only_retry" for e in ev)
    assert out["status"] == "resolved" and out["identifier"] == "10.1103/physrevlett.116.061102"


def test_c25_arxiv_id_in_input_is_looked_up_first(cfg, tmp_path):
    arxiv = FakeArxiv(ids=feed("arxiv_id_1207.7235.xml"))
    out, crossref, ev = run(cfg, tmp_path, "c25-higgs-cms-arxiv-id", arxiv)
    assert arxiv.calls[0] == ("ids", ["1207.7235"])
    assert out["status"] == "resolved" and out["identifier"] == "10.1016/j.physletb.2012.08.021"
    assert out["found_via_arxiv"] == "1207.7235"
    assert not [e for e in ev if e["event"] == "model_call" and e["step"] == "rewrite"]   # no rewrites needed


@pytest.mark.parametrize("case,arxiv", [
    ("c24-higgs-atlas", lambda: FakeArxiv([[]])),
    ("c26-ligo", lambda: FakeArxiv([[]])),
    ("c25-higgs-cms-arxiv-id", lambda: FakeArxiv([[]])),
])
def test_feature_off_reproduces_the_before_failures(cfg, tmp_path, case, arxiv):
    out, crossref, _ = run(cfg, tmp_path, case, arxiv(), feature=False)
    assert out["status"] != "resolved" and not crossref.dois


def test_feature_switch_also_restores_old_arxiv_query_and_author_parsing():
    """With the feature off, the arXiv client must behave exactly as before the feature:
    a collaboration is sent as au:, and arXiv author names are cut to their last word."""
    q = SourceQuery(title="Observation of a new particle", first_author="ATLAS Collaboration")
    assert build_search_query(q, collab_aware=False) == 'all:"observation of a new particle" AND au:ATLASCollaboration'
    assert build_search_query(q) == 'all:"observation of a new particle"'
    xml = (FIX / "arxiv_atlas_title.xml").read_text()
    assert parse_feed(xml, collab_aware=False)[0].authors[0] == "Collaboration"
    assert parse_feed(xml)[0].authors[0] == "ATLAS Collaboration"


def test_find_ids():
    assert find_ids("arXiv:1207.7235 CMS new boson 125 GeV") == ["1207.7235"]
    assert find_ids("see 1706.03762v7 and arXiv:1706.03762") == ["1706.03762"]
    assert find_ids("arXiv:hep-th/9901001") == ["hep-th/9901001"]
    for text in ["10.1016/j.physletb.2012.08.020", "Nature 521, 436-444 (2015)", "pp. 1234.5678",
                 "doi 10.1109/CVPR.2016.90", "hep-th/9901001 without prefix"]:
        assert find_ids(text) == [], text


def test_collaboration_names():
    assert is_collaboration("ATLAS Collaboration") and is_collaboration("The LIGO Scientific Collaboration")
    assert not is_collaboration("Abbott")
    assert author_key(" The ATLAS Collaboration") == "ATLAS Collaboration"
    assert author_key("Ashish Vaswani") == "Vaswani"
    q = SourceQuery(title="A title", first_author="ATLAS Collaboration")
    assert build_search_query(q) == 'all:"a title"'


def test_crossref_doi_lookup_404_returns_none(cfg, tmp_path):
    def handler(request):
        if "does-not-exist" in request.url.path:
            return httpx.Response(404, json={"status": "error"})
        return httpx.Response(200, json={"status": "ok", "message": doi_fixture("10.1103/PhysRevLett.116.061102")})
    client = CrossrefClient(cfg, Limiter("t"), http=httpx.Client(transport=httpx.MockTransport(handler)))
    log = RunLog(tmp_path, "doi")
    assert client.lookup_doi("10.9999/does-not-exist", log) is None
    rec = client.lookup_doi("10.1103/PhysRevLett.116.061102", log)
    assert rec.identifier == "10.1103/physrevlett.116.061102" and rec.record_type == "journal-article"
