"""API key: environment first, then the local key file, else asked once and saved (owner-only)."""
import json
import os
import stat
import sys
import types as pytypes

import pytest

from resolver import apikey
from resolver.model import GeminiClient, ModelNotConfigured, _is_bad_key, make_limiter


@pytest.fixture(autouse=True)
def no_env_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)


def test_prompted_once_then_reused(cfg):
    asked = []
    key = apikey.get(cfg, prompt=lambda msg: asked.append(msg) or "  my-test-key  ", interactive=True)
    assert key == "my-test-key" and len(asked) == 1
    p = apikey.key_path(cfg)
    assert p.read_text().strip() == "my-test-key"
    if sys.platform != "win32":
        assert stat.S_IMODE(p.stat().st_mode) == 0o600
        assert stat.S_IMODE(p.parent.stat().st_mode) == 0o700
    again = apikey.get(cfg, prompt=lambda msg: pytest.fail("asked twice"), interactive=True)
    assert again == "my-test-key"
    assert "key file" in apikey.source(cfg)


def test_environment_wins_over_file(cfg, monkeypatch):
    apikey.save(cfg, "file-key")
    monkeypatch.setenv("GEMINI_API_KEY", "env-key")
    assert apikey.get(cfg, interactive=False) == "env-key"
    assert apikey.source(cfg) == "environment variable GEMINI_API_KEY"


def test_not_interactive_and_no_key_fails_clearly(cfg):
    with pytest.raises(apikey.KeyUnavailable, match="set GEMINI_API_KEY"):
        apikey.get(cfg, interactive=False)
    with pytest.raises(apikey.KeyUnavailable, match="no API key entered"):
        apikey.get(cfg, prompt=lambda m: "   ", interactive=True)
    assert not apikey.key_path(cfg).exists()


def test_forget(cfg):
    apikey.save(cfg, "k")
    assert apikey.forget(cfg) and not apikey.key_path(cfg).exists()
    assert not apikey.forget(cfg)


def test_key_file_is_git_ignored():
    from pathlib import Path
    ignored = (Path(__file__).resolve().parent.parent / ".gitignore").read_text().split()
    assert ".secrets/" in ignored


def test_bad_key_error_becomes_a_clear_message(cfg_model, clock, log):
    from google.genai import errors
    bad = errors.APIError(400, {"error": {"code": 400, "message": "API key not valid. Please pass a valid API key.",
                                          "status": "INVALID_ARGUMENT",
                                          "details": [{"reason": "API_KEY_INVALID"}]}})
    assert _is_bad_key(bad)

    class Models:
        def generate_content(self, **kw):
            raise bad
    lim = make_limiter(cfg_model, clock=clock.clock, wall=clock.wall, sleep=clock.sleep)
    c = GeminiClient(cfg_model, lim, sdk_client=pytypes.SimpleNamespace(models=Models()), sleep=clock.sleep)
    with pytest.raises(ModelNotConfigured, match="--reset-key"):
        c.generate_json(step="parse", system="s", prompt="p", schema={}, log=log)


def test_key_never_written_to_logs(cfg_model, tmp_path, monkeypatch):
    """A full agent run with a key from the environment: the key string appears in no log line."""
    monkeypatch.setenv("GEMINI_API_KEY", "SECRET-KEY-123")
    from resolver.agent import Agent
    from test_agent import FakeModel, FakeSource, INPUT, PARSE_ATT
    out = Agent(cfg_model, model=FakeModel({"parse": [PARSE_ATT]}), crossref=FakeSource("crossref", [[]] * 4),
                arxiv=FakeSource("arxiv", [[]] * 2), log_dir=tmp_path / "runs").resolve(INPUT, "nokey")
    text = open(out["log_file"]).read()
    assert "SECRET-KEY-123" not in text and "SECRET-KEY-123" not in json.dumps(out)
