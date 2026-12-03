"""Wire config -> limiters -> clients -> Agent. Limiters are shared by every run."""
from __future__ import annotations

from .agent import Agent, on_limiter_wait
from .config import model_ready, path_in_base
from .model import GeminiClient, ModelNotConfigured, make_limiter as model_limiter
from .sources import arxiv as arxiv_mod
from .sources import crossref as crossref_mod


def build_agent(cfg: dict, *, require_model: bool = True) -> Agent:
    state = path_in_base(cfg, cfg["logging"]["state_dir"])
    cr = crossref_mod.CrossrefClient(cfg, crossref_mod.make_limiter(cfg, on_wait=on_limiter_wait))
    ax = arxiv_mod.ArxivClient(cfg, arxiv_mod.make_limiter(cfg, on_wait=on_limiter_wait))
    model = None
    missing = model_ready(cfg)
    if missing and require_model:
        raise ModelNotConfigured("model not configured, fill in config.toml: " + ", ".join(missing))
    if not missing:
        lim = model_limiter(cfg, state_path=state / "model_daily.json", on_wait=on_limiter_wait)
        model = GeminiClient(cfg, lim)
    return Agent(cfg, model=model, crossref=cr, arxiv=ax)
