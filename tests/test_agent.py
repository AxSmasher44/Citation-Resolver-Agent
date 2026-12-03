"""End-to-end flow with a scripted fake model and fake sources. No network, no key."""
import json

from conftest import load_fixture

from resolver.agent import Agent
from resolver.model import ModelResult
from resolver.sources.arxiv import parse_feed
from resolver.sources.crossref import parse_items


class FakeModel:
    def __init__(self, script):
        self.script = {k: list(v) for k, v in script.items()}
        self.calls = []

    def generate_json(self, *, step, system, prompt, schema, log):
        self.calls.append(step)
        data = self.script[step].pop(0)
        log.event(step, "model_call", fake=True, prompt=prompt, response_text=json.dumps(data))
        return ModelResult(data, json.dumps(data), {"total": 10}, 0.0)


class FakeSource:
    def __init__(self, name, results):
        self.name, self.results, self.queries = name, list(results), []

    def search(self, q, log, use_author=True):
        self.queries.append(q)
        self.use_author = getattr(self, "use_author", []) + [use_author]
        out = self.results.pop(0) if self.results else []
        log.event("search", "tool_call", tool=self.name, input=q.to_dict(), output=[c.brief() for c in out])
        return out


PARSE_ATT = {"topic": "transformer models with attention mechanisms", "title": "attention is all you need",
             "first_author": "Vaswani", "authors": ["Vaswani"], "venue": "", "year": "",
             "corrections": ["vasvani -> Vaswani"], "uncertain": ["first_author"]}
INPUT = "transformer models with attention mechanisms, attention is all you need vasvani"


def rw(title):
    return {"title": title, "first_author": "", "year": "", "venue": "", "free_text": "", "rationale": "try"}


def mk(cfg, tmp_path, model, cr, ax):
    return Agent(cfg, model=model, crossref=cr, arxiv=ax, log_dir=tmp_path / "runs")


def test_attention_resolves_by_code_with_duplicate_warning(cfg, tmp_path):
    cr = FakeSource("crossref", [parse_items(load_fixture("crossref_attention.json")["message"]["items"])])
    model = FakeModel({"parse": [PARSE_ATT]})
    out = mk(cfg, tmp_path, model, cr, FakeSource("arxiv", [])).resolve(INPUT)
    assert out["status"] == "resolved" and out["decided_by"] == "code"
    assert out["is_preprint"] is True and out["year"] == 2025
    assert any("vasvani -> Vaswani" in w for w in out["warnings"])
    assert model.calls == ["parse"]
    lines = [json.loads(l) for l in open(out["log_file"])]
    assert [l["event"] for l in lines][:2] == ["run_start", "plan"] and lines[-1]["event"] == "final_output"


def test_three_rewrites_on_crossref_then_arxiv(cfg, tmp_path):
    ax = FakeSource("arxiv", [parse_feed(load_fixture("arxiv_attention.xml"))])
    cr = FakeSource("crossref", [[], [], [], []])
    model = FakeModel({"parse": [PARSE_ATT], "rewrite": [rw("a"), rw("b"), rw("c")]})
    out = mk(cfg, tmp_path, model, cr, ax).resolve(INPUT)
    assert out["status"] == "resolved" and out["source"] == "arxiv" and out["identifier"] == "1706.03762"
    assert out["rewrites_used"] == 3
    assert out["sources_searched"] == ["crossref"] * 4 + ["arxiv"]


def test_repeated_rewrite_is_refused_and_counts(cfg, tmp_path):
    cr = FakeSource("crossref", [[], []])
    same = {"title": "attention is all you need", "first_author": "Vaswani", "year": "", "venue": "",
            "free_text": "", "rationale": "same"}
    model = FakeModel({"parse": [PARSE_ATT], "rewrite": [same, rw("x"), same]})
    out = mk(cfg, tmp_path, model, cr, FakeSource("arxiv", [])).resolve(INPUT)
    assert out["status"] == "not_found" and out["rewrites_used"] == 3
    assert len(cr.queries) == 2      # the duplicate query never ran
    ev = [json.loads(l)["event"] for l in open(out["log_file"])]
    assert ev.count("query_refused") == 2


def test_model_decides_between_two_close_candidates(cfg, tmp_path):
    from resolver.records import Candidate
    a = Candidate("crossref", "10.1/a", "doi", "Deep Learning", ["LeCun"], 2015, "2015", "journal-article")
    b = Candidate("crossref", "10.1/b", "doi", "Deep Learning Review", ["LeCun"], 2016, "2016", "journal-article")
    parse_out = {"topic": "", "title": "deep learning", "first_author": "LeCun", "authors": [], "venue": "",
                 "year": "2015", "corrections": [], "uncertain": []}
    cfg["agent"]["max_rewrites"] = 0
    model = FakeModel({"parse": [parse_out],
                       "decide": [{"choice": 0, "confidence": "high", "used_context": False, "reason": "match"},
                                  {"choice": 5, "confidence": "high", "used_context": False, "reason": "bad"}]})
    out = mk(cfg, tmp_path, model, FakeSource("crossref", [[a, b]]), FakeSource("arxiv", [[]])).resolve("lecun deep learning 2015")
    assert out["status"] == "resolved" and out["identifier"] == "10.1/a" and out["decided_by"] == "model"


def test_low_confidence_means_cant_tell(cfg, tmp_path):
    from resolver.records import Candidate
    a = Candidate("crossref", "10.1/a", "doi", "Deep Learning", ["LeCun"], 2015, "2015", "journal-article")
    b = Candidate("crossref", "10.1/b", "doi", "Deep Learning", ["Goodfellow"], 2016, "2016", "journal-article")
    parse_out = {"topic": "", "title": "deep learning", "first_author": "", "authors": [], "venue": "",
                 "year": "", "corrections": [], "uncertain": []}
    cfg["agent"]["max_rewrites"] = 0
    low = {"choice": 0, "confidence": "low", "used_context": False, "reason": "unsure"}
    model = FakeModel({"parse": [parse_out], "decide": [low, low]})
    out = mk(cfg, tmp_path, model, FakeSource("crossref", [[a, b]]), FakeSource("arxiv", [[]])).resolve("deep learning")
    assert out["status"] == "ambiguous" and "confidence low" in out["reason"]


def test_no_model_configured_is_a_clean_error(cfg, tmp_path):
    out = mk(cfg, tmp_path, None, FakeSource("crossref", []), FakeSource("arxiv", [])).resolve("anything")
    assert out["status"] == "error" and out["error_type"] == "ModelNotConfigured"


def test_raw_mode_without_model_until_decide(cfg, tmp_path):
    cfg["agent"]["use_parse"] = False
    cr = FakeSource("crossref", [parse_items(load_fixture("crossref_resnet.json")["message"]["items"])[:1]])
    out = mk(cfg, tmp_path, None, cr, FakeSource("arxiv", [])).resolve("Deep residual learning for image recognition")
    assert out["status"] == "resolved" and out["identifier"] == "10.1109/cvpr.2016.90"
    assert cr.queries[0].free_text
