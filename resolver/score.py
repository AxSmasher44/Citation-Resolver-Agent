"""Score a batch: python -m resolver.score <results.jsonl> <cases.jsonl>

Correct = returned identifier is one of the case's expected identifiers
(arXiv IDs compared without version), or the status matches expected_status.
"""
from __future__ import annotations

import json
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

from .runner import read_cases


def _norm(id_type: str, ident: str) -> str:
    ident = ident.strip().lower()
    if id_type == "arxiv":
        ident = re.sub(r"v\d+$", "", ident)
    if id_type == "doi":
        ident = re.sub(r"^https?://(dx\.)?doi\.org/", "", ident)
    return f"{id_type}:{ident}"


def judge(res: dict, case: dict) -> bool | None:
    exp = case.get("expected")
    exp_status = case.get("expected_status")
    if exp:
        if res.get("status") != "resolved":
            return False
        got = _norm(res.get("id_type", ""), res.get("identifier", ""))
        return got in {_norm(e["id_type"], e["id"]) for e in exp}
    if exp_status:
        allowed = [exp_status] if isinstance(exp_status, str) else list(exp_status)
        return res.get("status") in allowed
    return None


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__)
        return 2
    results = [json.loads(l) for l in Path(argv[0]).read_text().splitlines() if l.strip()]
    cases = {c["id"]: c for c in read_cases(Path(argv[1]))}
    verdicts, rows = Counter(), []
    for r in results:
        case = cases.get(r.get("case_id"))
        v = judge(r, case) if case else None
        verdicts["correct" if v else "wrong" if v is False else "unscored"] += 1
        rows.append((r.get("case_id"), r.get("status"), r.get("identifier", ""), v))
    statuses = Counter(r.get("status") for r in results)
    toks = [r["tokens"]["total"] for r in results if r.get("tokens")]
    secs = [r["elapsed_seconds"] for r in results if r.get("elapsed_seconds") is not None]
    print(f"runs: {len(results)}  statuses: {dict(statuses)}  verdicts: {dict(verdicts)}")
    if toks:
        print(f"tokens/run: mean {statistics.mean(toks):.0f}, max {max(toks)}")
    if secs:
        print(f"seconds/run: mean {statistics.mean(secs):.1f}, max {max(secs):.1f}")
    by_cat: dict[str, Counter] = {}
    for cid, _, _, v in rows:
        cat = (cases.get(cid) or {}).get("category", "uncategorized")
        by_cat.setdefault(cat, Counter())["correct" if v else "total_wrong" if v is False else "unscored"] += 1
    print("\nby category (correct / scored):")
    for cat, c in sorted(by_cat.items(), key=lambda kv: kv[1]["correct"] / max(1, kv[1]["correct"] + kv[1]["total_wrong"])):
        print(f"  {cat:20s} {c['correct']} / {c['correct'] + c['total_wrong']}")
    print("\nfailing or unscored runs:")
    for cid, st, ident, v in sorted(rows, key=lambda x: str(x[0])):
        if v is not True:
            print(f"  {cid}: status={st} got={ident or '-'} verdict={'unscored' if v is None else 'wrong'}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
