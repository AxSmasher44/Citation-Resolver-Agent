"""Where the Gemini API key comes from. Asked for once, then reused.

Order:
  1. the environment variable named in config (model.api_key_env, default GEMINI_API_KEY)
  2. the local key file (model.key_file, default .secrets/gemini_api_key), written on first use
  3. an interactive, hidden prompt; the answer is saved to the key file for later runs

The key file is created with owner-only permissions (0600, folder 0700) and is
git-ignored. The key is never written to a log, the config snapshot, or the output.
"""
from __future__ import annotations

import getpass
import os
import sys
from pathlib import Path
from typing import Callable, Optional

from .config import path_in_base


class KeyUnavailable(Exception):
    pass


def key_path(cfg: dict) -> Path:
    return path_in_base(cfg, cfg["model"].get("key_file", ".secrets/gemini_api_key"))


def source(cfg: dict) -> str:
    """Where a key would come from right now, without revealing it."""
    env = cfg["model"]["api_key_env"]
    if os.environ.get(env):
        return f"environment variable {env}"
    if _read_file(key_path(cfg)):
        return f"key file {cfg['model'].get('key_file', '.secrets/gemini_api_key')}"
    return "none yet (you will be asked on the first run)"


def _read_file(p: Path) -> Optional[str]:
    try:
        k = p.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    return k or None


def save(cfg: dict, key: str) -> Path:
    p = key_path(cfg)
    p.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(p.parent, 0o700)
    except OSError:
        pass
    fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(key.strip() + "\n")
    try:
        os.chmod(p, 0o600)
    except OSError:
        pass
    return p


def forget(cfg: dict) -> bool:
    p = key_path(cfg)
    if p.exists():
        p.unlink()
        return True
    return False


def get(cfg: dict, *, prompt: Callable[[str], str] = getpass.getpass,
        interactive: Optional[bool] = None) -> str:
    env = cfg["model"]["api_key_env"]
    k = os.environ.get(env, "").strip()
    if k:
        return k
    k = _read_file(key_path(cfg))
    if k:
        return k
    if interactive is None:
        interactive = sys.stdin.isatty()
    if not interactive:
        raise KeyUnavailable(f"no API key: set {env}, or run once in a terminal to be asked for it")
    k = prompt("Gemini API key (typing is hidden; saved locally for later runs): ").strip()
    if not k:
        raise KeyUnavailable("no API key entered")
    p = save(cfg, k)
    print(f"Saved the key to {p.relative_to(Path(cfg['_base_dir']))} (only you can read it; git ignores it).",
          file=sys.stderr)
    return k
