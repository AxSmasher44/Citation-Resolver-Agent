"""Phase 2 bug fix: rewrites can relax or replace a check, within code-enforced limits.

The replay tests feed the agent the exact Crossref results recorded in the Phase 2
batch logs (tests/fixtures/phase2_logged_runs.json, extracted from runs/c17-..., c19-...,
c24-..., c26-...). The model is scripted; nothing calls an API.
"""
import json
from pathlib import Path

import pytest

from resolver.agent import Agent
from resolver.model import ModelResult
from resolver.parse import Parsed
from resolver.present import format_result
from resolver.records import Candidate
from resolver.relax import Constraints
from resolver.runlog import RunLog
from resolver.sources import SourceQuery
from test_agent import FakeSource

LOGGED = json.loads((Path(__file__).parent / "fixtures" / "phase2_logged_runs.json").read_text())


def cands(results):
    return [Candidate(source=o["source"], identifier=o["id"], id_type=o["id_type"], title=o["title"],
                      authors=o["authors"], year=o["year"], date=o["date"], record_type=o["type"],
                      venue=o.get("venue")) for o in results]


class ScriptedModel:
    """parse -> the logged parse; rewrite -> scripted queries; decide -> pick the
    candidate whose title equals `pick_title` (or -1 when no candidate matches)."""

    def __init__(self, parsed, rewrites, pick_title=None):
        self.parsed, self.rewrites, self.pick_title = parsed, list(rewrites), pick_title
        self.calls = []

    def generate_json(self, *, step, system, prompt, schema, log):
        self.calls.append(step)
        if step == "parse":
            p = self.parsed
            data = {"topic": p["topic"] or "", "title": p["title"] or "", "first_author": p["first_author"] or "",
                    "authors": p["authors"], "venue": p["venue"] or "", "year": str(p["year"] or ""),
                    "corrections": p["corrections"], "uncertain": p["uncertain"]}
        elif step == "rewrite":
            data = self.rewrites.pop(0)
        else:
            shown = json.loads(prompt)["candidates"]
            idx = next((c["number"] for c in shown if c["title"] == self.pick_title), -1)
            data = {"choice": idx, "confidence": "high", "used_context": False, "reason": "scripted"}
        log.event(step, "model_call", fake=True, response_text=json.dumps(data))
        return ModelResult(data, json.dumps(data), {"total": 0}, 0.0)


def rewrite(q, changes):
    return {"title": q.get("title") or "", "first_author": q.get("first_author") or "",
            "year": str(q.get("year") or ""), "venue": q.get("venue") or "", "free_text": q.get("free_text") or "",
            "rationale": "scripted from the logged rewrite", "changes": changes}


def run(cfg, tmp_path, case, crossref_results, rewrites, pick_title=None):
    run_data = LOGGED[case]
    model = ScriptedModel(run_data["parsed"], rewrites, pick_title)
    agent = Agent(cfg, model=model, crossref=FakeSource("crossref", crossref_results),
                  arxiv=FakeSource("arxiv", [[]]), log_dir=tmp_path / "runs")
    out = agent.resolve(run_data["input"], case)
    events = [json.loads(l) for l in open(out["log_file"])]
    return out, events


def test_c17_year_relaxed_resolves_with_deviation(cfg, tmp_path):
    r = LOGGED["c17-alexnet-year-trap"]
    out, ev = run(cfg, tmp_path, "c17-alexnet-year-trap",
                  [cands(r["crossref_results"][0]), cands(r["crossref_results"][3])],
                  [rewrite(r["rewrite_queries"][2], [{"check": "year", "action": "relax", "reason": "later reprint"}])],
                  pick_title="ImageNet classification with deep convolutional neural networks")
    assert out["status"] == "resolved" and out["identifier"] == "10.1145/3065386"
    assert out["decided_by"] == "model"                        # never auto-accepted by code
    assert out["relaxed"][0]["check"] == "year" and out["relaxed"][0]["action"] == "relax"
    assert out["deviations"] == ["year cited 2012, record says 2017 (5 years later)"]
    assert any(e["event"] == "filter_keep_relaxed" for e in ev)
    text = format_result(out)
    assert "Relaxed: year" in text and "Differs from your input: year cited 2012, record says 2017" in text
    assert "rewrite" not in text.lower()


def test_c19_title_replaced_resolves(cfg, tmp_path):
    r = LOGGED["c19-einstein-translated"]
    out, _ = run(cfg, tmp_path, "c19-einstein-translated",
                 [cands(r["crossref_results"][0]), cands(r["crossref_results"][1])],
                 [rewrite(r["rewrite_queries"][0], [{"check": "title", "action": "replace", "reason": "German title"}])],
                 pick_title="Zur Elektrodynamik bewegter Körper")
    assert out["status"] == "resolved" and out["identifier"] == "10.1002/andp.19053221004"
    assert out["deviations"][0].startswith('title cited "On the electrodynamics of moving bodies"')
    assert 'Matched on title "Zur Elektrodynamik bewegter Körper" instead of the one in your input' in format_result(out)


@pytest.mark.parametrize("case,search_index,rewrite_index,wrong", [
    ("c24-higgs-atlas", 1, 0, "10.1063/1.4763484"),
    ("c26-ligo", 2, 1, "10.1111/j.1740-9713.2016.00896.x"),
])
def test_relaxing_author_does_not_let_wrong_records_through(cfg, tmp_path, case, search_index, rewrite_index, wrong):
    r = LOGGED[case]
    out, ev = run(cfg, tmp_path, case,
                  [cands(r["crossref_results"][0]), cands(r["crossref_results"][search_index])],
                  [rewrite(r["rewrite_queries"][rewrite_index],
                           [{"check": "first_author", "action": "relax", "reason": "collaboration paper"}]),
                   rewrite({"free_text": "a"}, []), rewrite({"free_text": "b"}, [])])
    weak = [e for e in ev if e["event"] == "filter_drop" and e["data"]["rule"] == "relaxed_match_too_weak"]
    assert wrong in [e["data"]["candidate"]["id"] for e in weak]
    assert out.get("identifier") != wrong


def _cons(cfg, **fields):
    return Constraints(Parsed(raw="x", parsed_by="model", **fields), cfg)


def test_bugfix_switch_off_reproduces_the_before_failure(cfg, tmp_path):
    """c19 with rewrite_check_changes = false: the German-title rewrite still runs, but the
    record is judged against the English title again and dropped, as in the first batch."""
    cfg["agent"]["rewrite_check_changes"] = False
    r = LOGGED["c19-einstein-translated"]
    out, ev = run(cfg, tmp_path, "c19-einstein-translated",
                  [cands(x) for x in r["crossref_results"]],
                  [rewrite(q, [{"check": "title", "action": "replace", "reason": "German title"}])
                   for q in r["rewrite_queries"]],
                  pick_title="Zur Elektrodynamik bewegter Körper")
    assert out["status"] == "not_found"
    assert any(e["event"] == "check_changes_disabled" for e in ev)
    drops = [e["data"] for e in ev if e["event"] == "filter_drop"
             and e["data"]["candidate"]["id"] == "10.1002/andp.19053221004"]
    assert drops and all(d["rule"] == "title_similarity" for d in drops)


def test_before_flag_on_the_command_line(monkeypatch, capsys):
    from resolver import __main__ as cli
    seen = {}

    def fake_build(cfg):
        seen["agent"] = dict(cfg["agent"])
        raise cli.ModelNotConfigured("stop here")
    monkeypatch.setattr("resolver.build.build_agent", fake_build)
    cli.main(["--before", "both", "x"])
    assert seen["agent"]["rewrite_check_changes"] is False and seen["agent"]["arxiv_published_lookup"] is False
    assert "switched off" in capsys.readouterr().err


def test_change_limits(cfg, log):
    c = _cons(cfg, title="T one", first_author="Smith", year=2012)
    q = SourceQuery(title="Other title", first_author="Smyth", year=2014)
    assert not c.propose([{"check": "title", "action": "relax"}], q, log)          # title only replaceable
    assert not c.propose([{"check": "venue", "action": "relax"}], q, log)          # unknown check
    assert c.propose([{"check": "year", "action": "relax"}], q, log)
    assert not c.propose([{"check": "first_author", "action": "relax"}], q, log)   # second relaxation
    assert c.propose([{"check": "title", "action": "replace"}], q, log)
    assert not c.propose([{"check": "first_author", "action": "replace"}], q, log) # title and author both
    eff = c.effective()
    assert eff.year is None and eff.title == "Other title" and eff.first_author == "Smith"


def test_change_needs_input_value_and_replacement_value(cfg, log):
    c = _cons(cfg, title="T one", first_author="Smith")
    assert not c.propose([{"check": "year", "action": "relax"}], SourceQuery(), log)           # no year in input
    assert not c.propose([{"check": "title", "action": "replace"}], SourceQuery(), log)       # nothing to replace with
    assert not c.propose([{"check": "title", "action": "replace"}], SourceQuery(title="T one"), log)  # same title
    assert not c.active()
