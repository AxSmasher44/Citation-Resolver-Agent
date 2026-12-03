"""Model client. The model and its limits are set in config.toml (gemini-3.5-flash-lite).

Implemented provider: Google Gemini through the google-genai SDK,
`client.models.generate_content`, with a JSON schema for structured output.

The SDK's own retries are left off (retry_options unset = a single attempt,
verified in google-genai 3.7.0 source), so the shared Limiter and our backoff
are the only things deciding when a request is sent.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from typing import Any, Optional, Protocol

from .backoff import call_with_backoff
from .config import model_ready
from .ratelimit import Limiter
from .runlog import RunLog

RETRYABLE_CODES = {408, 429, 500, 502, 503, 504}


class ModelNotConfigured(Exception):
    pass


class ModelOutputError(Exception):
    pass


@dataclass
class ModelResult:
    data: dict[str, Any]
    text: str
    usage: dict[str, int]
    latency_seconds: float


class ModelClient(Protocol):
    def generate_json(self, *, step: str, system: str, prompt: str, schema: dict, log: RunLog) -> ModelResult: ...


def make_limiter(cfg: dict, **kw) -> Limiter:
    lim = cfg["model"]["limits"]
    return Limiter(
        "model", rpm=lim["rpm"], rpd=lim["rpd"], tpm=lim["tpm"],
        tpd=None if lim["tpd"] == -1 else lim["tpd"],
        margin=lim["safety_margin"], reset_tz=lim["reset_timezone"], **kw,
    )


def _classify(exc: BaseException) -> tuple[bool, Optional[float]]:
    from google.genai import errors
    if isinstance(exc, errors.APIError):
        return (exc.code in RETRYABLE_CODES), None
    name = type(exc).__name__
    if "Timeout" in name or "Connect" in name or "Network" in name:
        return True, None
    return False, None


class GeminiClient:
    def __init__(self, cfg: dict, limiter: Limiter, *, sdk_client: Any = None, sleep=time.sleep):
        missing = model_ready(cfg)
        if missing:
            raise ModelNotConfigured("model not configured, fill in config.toml: " + ", ".join(missing))
        self.cfg = cfg
        self.m = cfg["model"]
        self.limiter = limiter
        self.sleep = sleep
        if sdk_client is not None:
            self.client = sdk_client
        else:
            from . import apikey
            try:
                key = apikey.get(cfg)
            except apikey.KeyUnavailable as exc:
                raise ModelNotConfigured(str(exc)) from None
            from google import genai
            from google.genai import types
            self.client = genai.Client(api_key=key, http_options=types.HttpOptions(
                timeout=int(self.m["timeout_seconds"] * 1000)))  # SDK timeout is in milliseconds

    def _config(self, system: str, schema: dict) -> Any:
        from google.genai import types
        kw: dict[str, Any] = {"system_instruction": system, "response_mime_type": "application/json",
                              "response_json_schema": schema}
        if "temperature" in self.m:
            kw["temperature"] = self.m["temperature"]
        if "max_output_tokens" in self.m:
            kw["max_output_tokens"] = self.m["max_output_tokens"]
        return types.GenerateContentConfig(**kw)

    def generate_json(self, *, step: str, system: str, prompt: str, schema: dict, log: RunLog) -> ModelResult:
        est = (len(system) + len(prompt) + len(json.dumps(schema))) // 4 + int(self.m["estimated_output_tokens"])
        config = self._config(system, schema)
        last_err: Optional[str] = None
        for attempt in (1, 2):  # malformed JSON: ask once more, then give up
            t0 = time.perf_counter()

            def once():
                with self.limiter.slot(est) as ticket:
                    resp = self.client.models.generate_content(model=self.m["name"], contents=prompt, config=config)
                    ticket.actual = _usage(resp).get("total") or est
                return resp

            def on_retry(n: int, exc: BaseException, delay: float) -> None:
                log.counts["retries"] += 1
                log.event(step, "retry_backoff", tool="model", attempt=n, error=str(exc)[:500],
                          delay_seconds=round(delay, 2))

            try:
                resp = call_with_backoff(once, classify=_classify, max_attempts=self.cfg["retry"]["max_attempts"],
                                         base_delay=self.cfg["retry"]["base_delay_seconds"],
                                         max_delay=self.cfg["retry"]["max_delay_seconds"],
                                         sleep=self.sleep, on_retry=on_retry)
            except Exception as exc:
                if _is_bad_key(exc):
                    raise ModelNotConfigured("Google rejected the API key (API_KEY_INVALID). "
                                             "Enter it again with: ./resolve --reset-key") from None
                raise
            latency = round(time.perf_counter() - t0, 3)
            usage = _usage(resp)
            text = getattr(resp, "text", None) or ""
            log.counts["model_calls"] += 1
            log.add_tokens(usage)
            log.event(step, "model_call", model=self.m["name"], attempt=attempt, system=system, prompt=prompt,
                      response_text=text, usage=usage, latency_seconds=latency)
            try:
                data = json.loads(text)
                if isinstance(data, dict):
                    return ModelResult(data, text, usage, latency)
                last_err = "response JSON is not an object"
            except json.JSONDecodeError as exc:
                last_err = f"invalid JSON: {exc}"
            log.event(step, "model_output_invalid", attempt=attempt, error=last_err)
        raise ModelOutputError(f"{step}: model returned unusable output twice ({last_err})")


def _is_bad_key(exc: BaseException) -> bool:
    """Gemini answers an invalid key with HTTP 400, reason API_KEY_INVALID (checked live 2026-12-03)."""
    code = getattr(exc, "code", None)
    return code in (400, 401, 403) and ("API_KEY_INVALID" in str(exc) or "API key not valid" in str(exc))


def _usage(resp: Any) -> dict[str, int]:
    u = getattr(resp, "usage_metadata", None)
    if u is None:
        return {}
    return {
        "prompt": getattr(u, "prompt_token_count", None) or 0,
        "output": getattr(u, "candidates_token_count", None) or 0,
        "thoughts": getattr(u, "thoughts_token_count", None) or 0,
        "total": getattr(u, "total_token_count", None) or 0,
    }
