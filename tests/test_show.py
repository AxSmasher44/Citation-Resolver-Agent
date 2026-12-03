"""The log viewer renders a real agent flow (scripted model and sources) in step order."""
import pytest
from conftest import load_fixture

from resolver import show
from resolver.agent import Agent
from resolver.sources.arxiv import parse_feed
from test_agent import INPUT, PARSE_ATT, FakeModel, FakeSource, rw


def _run(cfg, tmp_path):
    ax = FakeSource("arxiv", [parse_feed(load_fixture("arxiv_attention.xml"))])
    cr = FakeSource("crossref", [[], [], [], []])
    model = FakeModel({"parse": [PARSE_ATT], "rewrite": [rw("a"), rw("b"), rw("c")]})
    out = Agent(cfg, model=model, crossref=cr, arxiv=ax, log_dir=tmp_path / "runs").resolve(INPUT, "show-test")
    import json
    return [json.loads(l) for l in open(out["log_file"])]


def test_render_has_every_required_part_in_order(cfg, tmp_path):
    text = "\n".join(show.render(_run(cfg, tmp_path)))
    order = ["Input: 'transformer models", "PARSE the input", "Plan for this input:", "SEARCH crossref",
             "REWRITE 1 of 3", "REWRITE 3 of 3", "FALL BACK to arxiv", "SEARCH arxiv",
             "RESULT: RESOLVED  arxiv 1706.03762", "COST:"]
    pos = [text.index(s) for s in order]
    assert pos == sorted(pos)
    assert "corrections:  vasvani -> Vaswani" in text
    assert "searched crossref -> crossref -> crossref -> crossref -> arxiv" in text


def test_model_call_lines_sit_under_their_step(cfg, tmp_path):
    events = _run(cfg, tmp_path)
    for e in events:            # give fake model calls a usage so the line is printed
        if e["event"] == "model_call":
            e["data"]["usage"] = {"total": 10, "prompt": 7, "output": 3, "thoughts": 0}
            e["data"]["latency_seconds"] = 0.5
    lines = list(show.render(events))
    i = next(k for k, l in enumerate(lines) if "PARSE the input" in l)
    assert "model call: 0.5s, tokens 10" in lines[i + 1]


def test_latest_and_list(cfg, tmp_path, capsys):
    import os
    import time
    runs = tmp_path / "runs"
    events = _run(cfg, tmp_path)             # writes runs/show-test.jsonl
    old = runs / "older.jsonl"
    old.write_text(open(runs / "show-test.jsonl").read())
    past = time.time() - 3600
    os.utime(old, (past, past))
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text(open(show.__file__.replace("resolver/show.py", "config.toml")).read())
    assert [p.name for p in show.recent_logs(runs)] == ["show-test.jsonl", "older.jsonl"]
    show.main(["--latest", "--config", str(cfg_path)])
    assert "Run show-test" in capsys.readouterr().out
    show.main(["--list", "5", "--config", str(cfg_path)])
    out = capsys.readouterr().out
    assert "show-test" in out and "resolved 1706.03762" in out and out.index("show-test") < out.index("older")
    assert events


def test_find_log_prefix(tmp_path):
    (tmp_path / "c17-a.jsonl").write_text("")
    (tmp_path / "c18-a.jsonl").write_text("")
    (tmp_path / "c19-a.jsonl").write_text("")
    assert show.find_log("c17", tmp_path).name == "c17-a.jsonl"
    with pytest.raises(SystemExit):
        show.find_log("c1", tmp_path)
    with pytest.raises(SystemExit):
        show.find_log("zz", tmp_path)
