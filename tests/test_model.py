"""Gemini client with a fake SDK object: no network, no key."""
import types as pytypes

import pytest

from resolver.model import GeminiClient, ModelNotConfigured, ModelOutputError, make_limiter


class FakeModels:
    def __init__(self, texts):
        self.texts, self.calls = list(texts), []

    def generate_content(self, *, model, contents, config):
        self.calls.append((model, config))
        usage = pytypes.SimpleNamespace(prompt_token_count=5, candidates_token_count=3,
                                        thoughts_token_count=0, total_token_count=8)
        return pytypes.SimpleNamespace(text=self.texts.pop(0), usage_metadata=usage)


def client(cfg, texts, clock):
    lim = make_limiter(cfg, clock=clock.clock, wall=clock.wall, sleep=clock.sleep)
    sdk = pytypes.SimpleNamespace(models=FakeModels(texts))
    return GeminiClient(cfg, lim, sdk_client=sdk, sleep=clock.sleep), sdk.models, lim


def test_refuses_without_name_or_limits(cfg, clock):
    cfg["model"]["name"] = ""
    cfg["model"]["limits"].update(rpm=0, rpd=0, tpm=0, tpd=0)
    with pytest.raises(ModelNotConfigured) as e:
        GeminiClient(cfg, limiter=None, sdk_client=object())
    assert "model.name" in str(e.value) and "model.limits.rpm" in str(e.value)


def test_missing_key_env(cfg_model, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(ModelNotConfigured):
        GeminiClient(cfg_model, limiter=None)


def test_json_schema_config_and_usage(cfg_model, clock, log):
    c, models, lim = client(cfg_model, ['{"a": 1}'], clock)
    res = c.generate_json(step="parse", system="s", prompt="p", schema={"type": "object"}, log=log)
    assert res.data == {"a": 1} and res.usage["total"] == 8
    model_name, config = models.calls[0]
    assert model_name == "test-model"
    assert config.response_mime_type == "application/json" and config.response_json_schema == {"type": "object"}
    assert lim.usage_today["tokens"] == 8          # reservation reconciled to real usage
    assert log.tokens["total"] == 8


def test_malformed_json_asked_once_more(cfg_model, clock, log):
    c, models, _ = client(cfg_model, ["not json", '{"ok": true}'], clock)
    assert c.generate_json(step="parse", system="s", prompt="p", schema={}, log=log).data == {"ok": True}
    assert len(models.calls) == 2


def test_malformed_twice_raises(cfg_model, clock, log):
    c, _, _ = client(cfg_model, ["x", "[1]"], clock)
    with pytest.raises(ModelOutputError):
        c.generate_json(step="parse", system="s", prompt="p", schema={}, log=log)
