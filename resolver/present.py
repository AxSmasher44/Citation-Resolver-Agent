"""Readable terminal output for one result. The run log keeps the full JSON."""
from __future__ import annotations

import html
import re
import textwrap
from collections import Counter
from pathlib import Path

SOURCE = {"crossref": "Crossref", "arxiv": "arXiv", "arxiv-id": "arXiv by ID", "crossref-doi": "Crossref by DOI"}
ID_LABEL = {"doi": "DOI", "arxiv": "arXiv"}
INDENT = "  "


def _clean(text: str) -> str:
    """Crossref titles can carry HTML entities, sometimes double-escaped (&amp;amp;) and tags."""
    for _ in range(3):
        unescaped = html.unescape(text)
        if unescaped == text:
            break
        text = unescaped
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", text)).strip()


def _wrap(text: str) -> str:
    return textwrap.fill(text, width=100, initial_indent=INDENT, subsequent_indent=INDENT + "  ")


def _authors(names: list[str]) -> str:
    if not names:
        return ""
    return ", ".join(names[:4]) + (" et al." if len(names) > 4 else "")


def _type(record_type: str | None) -> str:
    if not record_type:
        return ""
    return "arXiv preprint" if record_type == "arxiv-preprint" else record_type.replace("-", " ")


def _times(n: int) -> str:
    return "once" if n == 1 else "twice" if n == 2 else f"{n} times"


def _searched(sources: list[str]) -> str:
    counts = Counter(sources)
    parts = [f"{SOURCE.get(s, s)} {_times(n)}" for s, n in counts.items()]
    return " and ".join(parts) if len(parts) <= 2 else ", ".join(parts)


def _duplicate_note(o: dict) -> str | None:
    dups = o.get("duplicates") or []
    via = o.get("found_via_arxiv")
    if via:   # the arXiv preprint is already named on the "found through arXiv" line
        dups = [d for d in dups if not (d.get("source") == "arxiv" and d.get("id") == via)]
    if not dups:
        return None
    mine = o.get("date") or ""
    others = [d.get("date") or "" for d in dups]
    if mine and all(mine >= x for x in others):
        which = "the newest"
    elif mine and all(mine <= x for x in others):
        which = "the oldest"
    else:
        which = "one of them"
    older = sorted({x for x in others if x and x < mine})
    note = f"{len(dups) + 1} records describe this work; returned {which}"
    return note + (f" (older ones: {', '.join(older)})" if older else "") + "."


def _warnings(o: dict) -> list[str]:
    out = []
    dup = _duplicate_note(o)
    if dup:
        out.append(dup)
    for w in o.get("warnings") or []:
        if "records describe this work" in w or w.startswith("Older duplicate dates"):
            continue                      # replaced by the short duplicate note
        if w.startswith("Returned a preprint"):
            continue                      # shown as the Preprint line
        if w.startswith("Input was corrected while parsing"):
            continue                      # rebuilt below without capitalization-only fixes
        out.append(w)
    fixes = []
    for c in (o.get("parsed") or {}).get("corrections") or []:
        a, sep, b = c.partition("->")
        if not sep or a.strip().lower() != b.strip().lower():
            fixes.append(c.strip())
    if fixes:
        out.append("Input was corrected while parsing: " + "; ".join(fixes))
    return out


def _footer(o: dict) -> list[str]:
    tok = (o.get("tokens") or {}).get("total") or 0
    secs = o.get("elapsed_seconds")
    cost = f"{secs:.1f} s" if isinstance(secs, (int, float)) else "time unknown"
    cost += f", {tok} tokens" if tok else ", no model calls"
    name = o.get("run_id") or (Path(o["log_file"]).stem if o.get("log_file") else None)
    lines = [f"{INDENT}Run: {cost}"]
    if name:
        lines.append(f"{INDENT}Full log: python -m resolver.show {name}")
    return lines


def format_result(o: dict) -> str:
    status = o.get("status")
    lines: list[str] = []
    if o.get("baseline"):
        lines.append(f"(script-only baseline {o['baseline']}, no model)")

    if status == "resolved":
        label = ID_LABEL.get(o.get("id_type"), o.get("id_type") or "ID")
        lines.append(f"Found: {label} {o.get('identifier')}")
        if o.get("title"):
            lines.append(_wrap(_clean(o["title"])))
        who = _authors(o.get("authors") or [])
        year = o.get("year")
        if who or year:
            lines.append(INDENT + (who + (f" ({year})" if year else "") if who else str(year)))
        kind = _type(o.get("record_type"))
        src = SOURCE.get(o.get("source"), o.get("source") or "")
        if kind or src:
            kind = kind if kind.startswith("arXiv") else kind[:1].upper() + kind[1:]
            lines.append(INDENT + (kind or "Record") + (f", from {src}" if src else ""))
        if o.get("url"):
            lines.append(INDENT + o["url"])
        if o.get("found_via_arxiv"):
            lines.append(f"{INDENT}Published version, found through arXiv {o['found_via_arxiv']}")
        if o.get("is_preprint"):
            lines.append(INDENT + "Preprint: no published version of this work was found.")
        for ch in o.get("relaxed") or []:
            name = ch.get("check", "").replace("_", " ")
            if ch.get("action") == "relax":
                lines.append(f"{INDENT}Relaxed: {name}")
            else:
                lines.append(_wrap(f'Matched on {name} "{ch.get("value")}" instead of the one in your input'))
        if o.get("deviations"):
            lines.append(_wrap("Differs from your input: " + "; ".join(o["deviations"])))
        if o.get("decided_by") == "model" and o.get("confidence"):
            lines.append(f"{INDENT}Confidence: {o['confidence']} (model)")
        for w in _warnings(o):
            lines.append(_wrap(f"Note: {w}"))

    elif status in ("not_found", "ambiguous"):
        lines.append("Not found." if status == "not_found" else "Can't tell which paper this is.")
        if o.get("reason"):
            lines.append(_wrap(f"Reason: {o['reason']}"))
        closest = (o.get("closest") or [])[:3]
        if closest:
            lines.append(INDENT + "Closest matches:")
            for c in closest:
                year = f" ({c['year']})" if c.get("year") else ""
                lines.append(_wrap(f"- {ID_LABEL.get(c.get('id_type'), '')} {c.get('id')}: "
                                   f"{_clean(c.get('title') or '')}{year}"))
        if o.get("sources_searched"):
            rw = o.get("rewrites_used") or 0
            lines.append(f"{INDENT}Searched {_searched(o['sources_searched'])}"
                         + (f", {rw} query rewrite{'s' if rw != 1 else ''}" if rw else ""))

    elif status == "budget_exhausted":
        lines.append("Stopped: the model's daily budget is used up.")
        if o.get("error"):
            lines.append(_wrap(o["error"]))
    elif status == "error":
        lines.append(f"Error: {o.get('error') or 'the run failed'}")
    else:
        lines.append(f"Status: {status}")

    lines.extend(_footer(o))
    return "\n".join(lines)
