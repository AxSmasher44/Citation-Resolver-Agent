"""Command line.

  python -m resolver "attention is all you need vasvani"      resolve one input
  python -m resolver --batch cases/example.jsonl                resolve many in parallel
  python -m resolver --baseline A "text"                        script-only baseline (A or B), no model
  python -m resolver --baseline B --batch cases/example.jsonl
  python -m resolver --check                                    show what is still unconfigured
  python -m resolver --before bugfix "text"                     run with a Phase 2 change off (bugfix|feature|both)
  python -m resolver --reset-key                                forget the saved API key and ask again
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import baselines
from .config import load, model_ready, path_in_base
from .model import ModelNotConfigured
from .present import format_result
from .runlog import RunLog
from .runner import read_cases, run_batch


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="resolver", description="Resolve a messy citation to a DOI or arXiv ID.")
    ap.add_argument("text", nargs="?", help="citation text to resolve")
    ap.add_argument("--batch", type=Path, help="cases.jsonl to run in parallel")
    ap.add_argument("--baseline", choices=["A", "B"], help="run a script-only baseline instead of the agent")
    ap.add_argument("--config", type=Path, help="path to config.toml")
    ap.add_argument("--check", action="store_true", help="report missing configuration and exit")
    ap.add_argument("--reset-key", action="store_true",
                    help="forget the saved API key and ask for it again (then exit unless a citation is given)")
    ap.add_argument("--before", choices=["bugfix", "feature", "both"],
                    help="switch off a Phase 2 change for this run only (to show the 'before' behaviour): "
                         "bugfix = rewrites can't change checks; feature = no published-version lookup via arXiv")
    args = ap.parse_args(argv)
    cfg = load(args.config)
    if args.before in ("bugfix", "both"):
        cfg["agent"]["rewrite_check_changes"] = False
    if args.before in ("feature", "both"):
        cfg["agent"]["arxiv_published_lookup"] = False
    if args.before:
        print(f"(running with the Phase 2 {args.before} switched off)", file=sys.stderr)

    from . import apikey
    if args.reset_key:
        removed = apikey.forget(cfg)
        print("Removed the saved API key." if removed else "No saved API key to remove.", file=sys.stderr)
        try:
            apikey.get(cfg)
        except apikey.KeyUnavailable as exc:
            print(f"Cannot ask for a key: {exc}", file=sys.stderr)
            return 1
        if not args.text and not args.batch:
            return 0

    if args.check:
        missing = model_ready(cfg)
        print("model: " + ("ready" if not missing else "NOT configured, missing: " + ", ".join(missing))
              + f" ({cfg['model']['name']})")
        print(f"API key: {apikey.source(cfg)}")
        return 0 if not missing else 1

    if not args.text and not args.batch:
        ap.error("give a citation text or --batch FILE")

    if args.baseline:
        from .agent import on_limiter_wait
        from .sources import crossref as crossref_mod
        cr = crossref_mod.CrossrefClient(cfg, crossref_mod.make_limiter(cfg, on_wait=on_limiter_wait))
        log_dir = path_in_base(cfg, cfg["logging"]["dir"])

        def resolve(text: str, run_id: str | None = None) -> dict:
            log = RunLog(log_dir, f"baseline{args.baseline}-{run_id}" if run_id else None)
            if args.baseline == "A":
                return baselines.baseline_a(text, cr, log)
            return baselines.baseline_b(text, cr, cfg, log)
        usage = None
        label = f"baseline{args.baseline}"
    else:
        from .build import build_agent
        try:
            agent = build_agent(cfg)
        except ModelNotConfigured as exc:
            print(f"Cannot run the agent: {exc}", file=sys.stderr)
            return 1
        resolve = agent.resolve
        usage = (lambda: agent.model.limiter.usage_today) if agent.model else None
        label = "agent"

    if args.batch:
        path = run_batch(cfg, read_cases(args.batch), resolve, label, usage)
        print(f"\nresults: {path}\nscore:   python -m resolver.score {path} {args.batch}")
        print("logs:    python -m resolver.show <case id, e.g. c17>   or   python -m resolver.show --list 30")
        return 0
    out = resolve(args.text)
    print(format_result(out))   # the full JSON result is in the run log
    # an answer (including "not found" / "can't tell") is success; a failed run is not
    return 0 if out.get("status") in ("resolved", "not_found", "ambiguous") else 1


if __name__ == "__main__":
    sys.exit(main())
