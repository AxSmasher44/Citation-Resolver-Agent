"""Parse step (model): split the free-text input into a topic phrase and citation fields.

The JSON schema uses only string / array / object types, with "" meaning
"absent". This avoids relying on null-type support in the model's JSON schema
handling, which was not verified.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from datetime import date
from typing import Optional

from .model import ModelClient
from .runlog import RunLog

SYSTEM = """You parse messy academic citation strings. The input may mix a topic phrase
(words describing the subject, used as context) with citation fragments (title words,
author names, venue, year). Return JSON only.

Rules:
- Never invent a value. If a field is not in the input, return "" (or [] for lists).
- title: your best reading of the cited paper's title from the input. Fix obvious typos.
- first_author: the first author's surname only. Fix obvious misspellings.
- authors: every author surname present in the input, in order.
- venue: journal or conference name or abbreviation exactly as hinted in the input.
- year: four digits if present in the input, else "".
- topic: the subject phrase that is not part of the citation itself, else "".
- corrections: one string per fix you made, formatted "original -> corrected".
- uncertain: names of fields you are unsure about (for example "title", "first_author")."""

SCHEMA = {
    "type": "object",
    "properties": {
        "topic": {"type": "string"},
        "title": {"type": "string"},
        "first_author": {"type": "string"},
        "authors": {"type": "array", "items": {"type": "string"}},
        "venue": {"type": "string"},
        "year": {"type": "string"},
        "corrections": {"type": "array", "items": {"type": "string"}},
        "uncertain": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["topic", "title", "first_author", "authors", "venue", "year", "corrections", "uncertain"],
}


@dataclass
class Parsed:
    raw: str
    parsed_by: str                      # "model" | "none" (raw-input mode)
    topic: Optional[str] = None
    title: Optional[str] = None
    first_author: Optional[str] = None
    authors: list[str] = field(default_factory=list)
    venue: Optional[str] = None
    year: Optional[int] = None
    corrections: list[str] = field(default_factory=list)
    uncertain: list[str] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)   # code-side validation notes

    @property
    def has_fields(self) -> bool:
        return bool(self.title or self.first_author or self.year or self.venue)

    def to_dict(self) -> dict:
        return asdict(self)


def _s(v) -> Optional[str]:
    if not isinstance(v, str):
        return None
    v = v.strip()
    return v or None


def from_model_output(raw: str, data: dict) -> Parsed:
    p = Parsed(raw=raw, parsed_by="model")
    p.topic, p.title, p.venue = _s(data.get("topic")), _s(data.get("title")), _s(data.get("venue"))
    p.first_author = _s(data.get("first_author"))
    p.authors = [a.strip() for a in data.get("authors") or [] if isinstance(a, str) and a.strip()]
    p.corrections = [c for c in data.get("corrections") or [] if isinstance(c, str)]
    p.uncertain = [u for u in data.get("uncertain") or [] if isinstance(u, str)]
    y = _s(data.get("year"))
    if y:
        if re.fullmatch(r"\d{4}", y) and 1600 <= int(y) <= date.today().year + 1:
            p.year = int(y)
            if y not in raw:
                p.problems.append(f"year {y} does not appear in the input; kept but marked uncertain")
                p.uncertain.append("year")
        else:
            p.problems.append(f"year {y!r} rejected (not a plausible 4-digit year)")
    for k in ("topic", "title", "first_author", "venue", "authors", "year", "corrections", "uncertain"):
        if k not in data:
            p.problems.append(f"model output missing field {k!r}")
    return p


def parse(raw: str, model: ModelClient, log: RunLog) -> Parsed:
    result = model.generate_json(step="parse", system=SYSTEM, prompt=f"Input:\n{raw}", schema=SCHEMA, log=log)
    p = from_model_output(raw, result.data)
    log.event("parse", "parse_output", parsed=p.to_dict())
    return p


def raw_mode(raw: str, log: RunLog) -> Parsed:
    p = Parsed(raw=raw, parsed_by="none")
    log.event("parse", "parse_skipped", reason="agent.use_parse = false, raw input sent to sources", parsed=p.to_dict())
    return p
