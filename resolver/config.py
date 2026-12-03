"""Load and validate config.toml."""
from __future__ import annotations

import copy
import tomllib
from pathlib import Path
from typing import Any

DEFAULT_PATH = Path(__file__).resolve().parent.parent / "config.toml"


class ConfigError(Exception):
    pass


def load(path: str | Path | None = None) -> dict[str, Any]:
    p = Path(path) if path else DEFAULT_PATH
    with open(p, "rb") as f:
        cfg = tomllib.load(f)
    cfg["_base_dir"] = str(p.resolve().parent)
    _validate(cfg)
    return cfg


def _validate(cfg: dict[str, Any]) -> None:
    agent = cfg["agent"]
    if agent["duplicate_policy"] not in ("latest", "earliest", "ambiguous"):
        raise ConfigError("agent.duplicate_policy must be latest, earliest or ambiguous")
    if agent["cant_tell"] not in ("both", "model", "score"):
        raise ConfigError("agent.cant_tell must be both, model or score")
    if not cfg["arxiv"]["base_url"].startswith("https://"):
        raise ConfigError("arxiv.base_url must use HTTPS (plain HTTP returned empty responses)")


def model_ready(cfg: dict[str, Any]) -> list[str]:
    """Return the list of missing model settings. Empty list = ready."""
    m = cfg["model"]
    missing = []
    if m.get("provider") != "gemini":
        missing.append("model.provider (only 'gemini' is implemented)")
    if not m.get("name"):
        missing.append("model.name")
    lim = m.get("limits", {})
    for k in ("rpm", "rpd", "tpm", "tpd"):
        if not lim.get(k):
            missing.append(f"model.limits.{k}")
    return missing


def redacted(cfg: dict[str, Any]) -> dict[str, Any]:
    """Config snapshot safe to write into logs (no secrets are stored in config, but strip internals)."""
    c = copy.deepcopy(cfg)
    c.pop("_base_dir", None)
    return c


def path_in_base(cfg: dict[str, Any], rel: str) -> Path:
    return Path(cfg["_base_dir"]) / rel
