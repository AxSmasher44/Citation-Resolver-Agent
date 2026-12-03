"""Print one run's log as readable steps.

  python -m resolver.show runs/c17-alexnet-year-trap-061814927712.jsonl
  python -m resolver.show c17                 # any unique file-name prefix inside runs/
  python -m resolver.show c17 --full          # also print model prompts and every search result

Reads the JSONL log only. Nothing is re-run and no API is called.
"""
from __future__ import annotations

import argparse
import json
import sys
import textwrap
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

from .config import load, path_in_base

WIDTH = 100


def _ts(s: str) -> datetime:
    return datetime.fromisoformat(s)


def _q(s: Any) -> str:
    return "-" if s in (None, "", []) else str(s)


def _wrap(text: str, indent: str) -> str:
    return textwrap.fill(text, width=WIDTH, initial_indent=indent, subsequent_indent=indent)


def _record(o: dict) -> str:
    authors = o.get("authors") or []
    first = authors[0] if authors else "-"
    return f"{o.get('id')} | {o.get('type')} | {_q(o.get('year'))} | {first} | {(o.get('title') or '')[:60]}"


def _query_text(inp: dict) -> str:
    if "search_query" in inp:
        return f"arXiv query: {inp['search_query']}"
    parts = []
    if inp.get("query.bibliographic"):
        parts.append(f"text: \"{inp['query.bibliographic']}\"")
    if inp.get("query.author"):
        parts.append(f"author: \"{inp['query.author']}\"")
    if not parts:  # fake sources in tests log a SourceQuery dict
        parts = [f"{k}: \"{v}\"" for k, v in inp.items() if v not in (None, "")]
    return ", ".join(parts) or "(empty)"


def _fields(q: dict) -> str:
    return ", ".join(f"{k}={v!r}" for k, v in q.items() if v not in (None, "")) or "(empty)"


def render(events: list[dict], full: bool = False) -> Iterable[str]:
    if not events:
        yield "(empty log)"
        return
    t0 = _ts(events[0]["ts"])
    n = 0
    pending: list[str] = []   # model-call lines, printed under the step they belong to

    def head(e: dict, title: str) -> str:
        nonlocal n
        n += 1
        return f"\n[{n}] +{(_ts(e['ts']) - t0).total_seconds():5.1f}s  {title}"

    def flush() -> Iterable[str]:
        while pending:
            yield pending.pop(0)

    for e in events:
        ev, d = e["event"], e["data"]
        if ev in ("final_output", "exception"):
            yield from flush()   # anything still queued (e.g. a model call before a crash) is shown
        if ev == "run_start":
            yield f"Run {e['run_id']}  ({e['ts'][:19].replace('T', ' ')} UTC)"
            yield f"Input: {d.get('input')!r}"
            if d.get("baseline"):
                yield f"Mode:  script-only baseline {d['baseline']} (no model)"
            elif isinstance(d.get("config"), dict):
                m = d["config"].get("model", {})
                yield f"Model: {m.get('name') or '(not set)'}"
        elif ev == "plan":
            has_specific = any(x["event"] == "plan_for_input" for x in events)
            if has_specific and not full:
                continue          # newer logs: the concrete plan after the parse replaces the general one
            yield "General approach:" if has_specific else "Plan:"
            for i, s in enumerate(d.get("steps", []), 1):
                yield f"   {i}. {s}"
        elif ev == "model_call":
            u = d.get("usage") or {}
            if u:
                pending.append(f"      model call: {d.get('latency_seconds', 0):.1f}s, tokens {u.get('total', 0)} "
                               f"(prompt {u.get('prompt', 0)}, output {u.get('output', 0)}, "
                               f"thinking {u.get('thoughts', 0)})")
            if full:
                pending.append(f"      prompt (attempt {d.get('attempt')}):")
                pending.append(textwrap.indent((d.get("prompt") or "")[:4000], "        | "))
                pending.append("      response:")
                pending.append(textwrap.indent((d.get("response_text") or "")[:4000], "        | "))
        elif ev == "parse_output":
            p = d["parsed"]
            yield head(e, "PARSE the input (model)")
            yield from flush()
            yield f"      title:        {_q(p.get('title'))}"
            yield f"      first author: {_q(p.get('first_author'))}    year: {_q(p.get('year'))}    venue: {_q(p.get('venue'))}"
            yield f"      topic phrase: {_q(p.get('topic'))}"
            if p.get("corrections"):
                yield f"      corrections:  {'; '.join(p['corrections'])}"
            if p.get("uncertain"):
                yield f"      uncertain:    {', '.join(p['uncertain'])}"
            for prob in p.get("problems") or []:
                yield f"      check:        {prob}"
        elif ev == "parse_skipped":
            yield head(e, "PARSE skipped")
            yield f"      {d.get('reason')}"
        elif ev == "initial_query":
            yield f"      first search uses: {_fields(d['query'])}"
        elif ev == "tool_call":
            tool = d.get("tool", "?")
            status = f"HTTP {d['http_status']}" if d.get("http_status") else ("FAILED" if d.get("ok") is False else "")
            lat = f", {d['latency_seconds']:.1f}s" if d.get("latency_seconds") is not None else ""
            yield head(e, f"SEARCH {tool} ({status}{lat})".replace("( ,", "(").replace("()", ""))
            yield from flush()
            yield _wrap(_query_text(d.get("input") or {}), "      ")
            if d.get("ok") is False:
                yield f"      error: {d.get('error')}"
                continue
            out = d.get("output") or []
            yield f"      {len(out)} result(s):"
            for i, o in enumerate(out if full else out[:5], 1):
                extra = f"  [arXiv DOI -> {o['arxiv_doi']}]" if o.get("arxiv_doi") else ""
                yield f"        {i:2d}. {_record(o)}{extra}"
            if not full and len(out) > 5:
                yield f"        ... {len(out) - 5} more (use --full)"
        elif ev == "tool_skipped":
            yield head(e, f"SEARCH {d.get('tool')} skipped")
            yield f"      {d.get('reason')}"
        elif ev == "filter_drop":
            c = d["candidate"]
            yield f"      dropped {c.get('id')} by {d.get('rule')}: {d.get('detail')}"
        elif ev == "plan_for_input":
            yield "Plan for this input:"
            for i, s in enumerate(d.get("steps", []), 1):
                yield textwrap.fill(f"{i}. {s}", width=WIDTH, initial_indent="   ", subsequent_indent="      ")
        elif ev == "published_check":
            yield head(e, "CHECK arXiv for a published version")
            yield _wrap(f"{d.get('reason')} (holding {d.get('provisional')})", "      ")
        elif ev == "published_check_result":
            yield ("      published version found" if d.get("found_published")
                   else "      no published version found; answering with the preprint") + f": {d.get('answer')}"
        elif ev == "arxiv_id_lookup":
            yield head(e, f"ARXIV ID in the input: {', '.join(d.get('ids') or [])}")
            yield from flush()
        elif ev == "arxiv_title_only_retry":
            yield _wrap(f"retrying arXiv by title only: {d.get('reason')}", "      ")
        elif ev == "arxiv_doi_followed":
            yield (f"      arXiv {d.get('arxiv')} points to DOI {d.get('doi')}: "
                   + (f"Crossref has it ({d.get('record_type')})" if d.get("found") else "not in Crossref"))
        elif ev == "doi_lookup_skipped":
            yield f"      skipped DOI {d.get('doi')} of arXiv {d.get('arxiv')}: {d.get('reason')}"
        elif ev == "filter_keep_linked":
            c = d["candidate"]
            yield (f"      kept {c.get('id')} as the published version of arXiv {d.get('arxiv')} "
                   f"(its own record fails {d.get('failed_on_input')}: {d.get('detail')})")
        elif ev == "filter_keep_relaxed":
            c = d["candidate"]
            yield (f"      kept {c.get('id')} only with changed checks (fails {d.get('failed_on_input')} on the input): "
                   + "; ".join(d.get("deviations") or []))
        elif ev == "constraints_changed":
            for ch in d.get("accepted") or []:
                what = "relax" if ch["action"] == "relax" else f"replace with {ch.get('value')!r}"
                yield _wrap(f"check change accepted: {ch['check']} -> {what} ({ch.get('reason')})", "      ")
            for r in d.get("refused") or []:
                yield _wrap(f"check change refused: {r.get('check')} {r.get('action')}: {r.get('why')}", "      ")
        elif ev == "filter_summary":
            yield f"      FILTER kept {d.get('kept')} of {d.get('received')}" + \
                  (f": {', '.join(d['kept_ids'])}" if d.get("kept_ids") else "")
        elif ev == "dedupe_groups":
            groups = d.get("detail") or []
            yield f"      DEDUPE {d.get('records')} record(s) -> {d.get('groups')} group(s)"
            for g in groups[:3]:
                ch = g.get("chosen") or {}
                yield f"        group: chose {_q(ch.get('id'))} ({_q(ch.get('date'))}), {len(g.get('members', []))} member(s)"
                for w in g.get("warnings", []):
                    yield _wrap(f"warning: {w}", "          ")
        elif ev == "route":
            label = {"accept_code": "accept in code", "decide": "ask the model to decide",
                     "retry": "nothing usable, rewrite or fall back"}.get(d.get("decision"), d.get("decision"))
            yield f"      ROUTE {label} ({d.get('reason')})"
        elif ev == "decision":
            yield head(e, "DECIDE (model)")
            yield from flush()
            ch = d.get("choice")
            yield f"      choice: {'none' if ch == -1 else ch}{'' if d.get('valid_index') or ch == -1 else ' (invalid index)'}"
            yield f"      confidence: {_q(d.get('confidence_raw'))}    used topic phrase: {d.get('used_context')}"
            yield _wrap(f"reason: {d.get('reason')}", "      ")
        elif ev == "verify":
            yield f"      VERIFY {'passed' if d.get('ok') else 'failed'}" + \
                  ("" if d.get("ok") else ": " + "; ".join(d.get("problems", [])))
        elif ev == "rewrite_proposed":
            yield head(e, f"REWRITE {d.get('number')} of {d.get('limit')} (model proposes, {d.get('source')})")
            yield from flush()
            yield f"      new search: {_fields(d.get('query') or {})}"
            yield _wrap(f"why: {d.get('rationale')}", "      ")
        elif ev == "query_refused":
            yield f"      REFUSED to run it: {d.get('reason')} (the rewrite still counts)"
        elif ev == "fallback":
            yield head(e, f"FALL BACK to {d.get('to')}")
            yield f"      {d.get('reason')}"
            yield from flush()
        elif ev == "rate_limit_wait":
            pending.append(f"      waited {d.get('seconds'):.1f}s first, {d.get('limiter')} rate limit ({d.get('reason')})")
        elif ev == "retry_backoff":
            pending.append(f"      retried {d.get('tool')} after {d.get('delay_seconds')}s "
                           f"(attempt {d.get('attempt')} failed: {str(d.get('error'))[:120]})")
        elif ev == "model_output_invalid":
            pending.append(f"      model output unusable (attempt {d.get('attempt')}): {d.get('error')}")
        elif ev == "exception":
            yield head(e, "CRASH")
            yield textwrap.indent(str(d.get("traceback", ""))[-2000:], "      ")
        elif ev == "final_output":
            yield from _final(d.get("output") or {})
        else:
            yield f"      ({e['step']}/{ev}) {json.dumps(d, default=str)[:200]}"


def _final(o: dict) -> Iterable[str]:
    yield "\n" + "=" * WIDTH
    st = (o.get("status") or "?").upper()
    if o.get("status") == "resolved":
        yield f"RESULT: {st}  {o.get('id_type', '')} {o.get('identifier')}  ({o.get('source')}, {_q(o.get('record_type'))})"
        yield f"        {o.get('title')}  ({_q(o.get('year'))})"
        if o.get("decided_by"):
            yield f"        decided by {o.get('decided_by')}" + \
                  (f", confidence {o['confidence']}" if o.get("confidence") else "") + \
                  (f", score {o['score']}" if o.get("score") is not None else "")
        for w in o.get("warnings") or []:
            yield _wrap(f"warning: {w}", "        ")
    else:
        yield f"RESULT: {st}"
        for k in ("reason", "error"):
            if o.get(k):
                yield _wrap(f"{k}: {o[k]}", "        ")
        for c in o.get("closest") or []:
            yield f"        closest: {_record(c)}"
    tok = o.get("tokens") or {}
    cnt = o.get("counts") or {}
    wait = o.get("rate_limit_wait_seconds")
    yield (f"COST:   {o.get('elapsed_seconds')}s" + (f" (of which {wait}s waiting on rate limits)" if wait else "") +
           f" | tokens {tok.get('total', 0)} (prompt {tok.get('prompt', 0)}, output {tok.get('output', 0)}, "
           f"thinking {tok.get('thoughts', 0)})")
    yield (f"        model calls {cnt.get('model_calls', 0)}, tool calls {cnt.get('tool_calls', 0)}, "
           f"rewrites {cnt.get('rewrites', 0)}, retries {cnt.get('retries', 0)}"
           + (f", searched {' -> '.join(o['sources_searched'])}" if o.get("sources_searched") else ""))
    yield "=" * WIDTH


def find_log(arg: str, runs_dir: Path) -> Path:
    p = Path(arg)
    if p.is_file():
        return p
    matches = sorted(runs_dir.glob(f"{arg}*.jsonl"))
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise SystemExit(f"no log matching {arg!r} in {runs_dir}")
    listed = "\n  ".join(m.name for m in matches[:20])
    raise SystemExit(f"{len(matches)} logs match {arg!r}, be more specific (or use --latest / --list):\n  {listed}")


def recent_logs(runs_dir: Path) -> list[Path]:
    """Run logs in runs/, newest first. Batch results files live in sub-folders and are not included."""
    return sorted(runs_dir.glob("*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)


def _summary(path: Path) -> str:
    first, last = None, None
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            e = json.loads(line)
        except json.JSONDecodeError:
            break
        first = first or e
        last = e
    inp = ((first or {}).get("data") or {}).get("input", "")
    status = "running/unfinished"
    if last and last.get("event") == "final_output":
        o = last["data"]["output"]
        status = (o.get("status") or "?") + (f" {o['identifier']}" if o.get("identifier") else "")
    when = datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
    return f"{when}  {path.stem:45s} {status:35s} {inp[:50]!r}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="resolver.show", description="Print one run's log as readable steps.")
    ap.add_argument("log", nargs="?", help="path to a run log, or a unique file-name prefix inside runs/")
    ap.add_argument("--latest", action="store_true", help="show the most recent run")
    ap.add_argument("--list", nargs="?", const=10, type=int, metavar="N",
                    help="list the N most recent runs (default 10) with input and result")
    ap.add_argument("--full", action="store_true", help="include model prompts/responses and every search result")
    ap.add_argument("--config", type=Path, help="path to config.toml (to find the runs folder)")
    args = ap.parse_args(argv)
    cfg = load(args.config)
    runs_dir = path_in_base(cfg, cfg["logging"]["dir"])

    if args.list is not None:
        logs = recent_logs(runs_dir)[: args.list]
        if not logs:
            print(f"no run logs in {runs_dir}")
        for p in logs:
            print(_summary(p))
        print("\nview one with: python -m resolver.show <name>   (a unique start of the name is enough)")
        return 0
    if args.latest:
        logs = recent_logs(runs_dir)
        if not logs:
            raise SystemExit(f"no run logs in {runs_dir}")
        path = logs[0]
    elif args.log:
        path = find_log(args.log, runs_dir)
    else:
        ap.error("give a log name, --latest or --list")
    events = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            break   # a run still being written can end in a half-written line
    if events and not all(k in events[0] for k in ("ts", "event", "data")):
        raise SystemExit(f"{path} is not a run log. For a batch results file use: python -m resolver.score "
                         f"{path} <cases.jsonl>")
    print(f"Log file: {path}")
    for line in render(events, full=args.full):
        print(line)
    if events and events[-1]["event"] != "final_output":
        print("\n(no final output in this log: the run is still going, or it stopped before finishing)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
