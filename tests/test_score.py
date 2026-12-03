from pathlib import Path

from resolver.runner import read_cases
from resolver.score import judge

CASES = Path(__file__).resolve().parent.parent / "cases" / "test_set.jsonl"


def test_test_set_is_well_formed():
    cases = read_cases(CASES)
    assert len(cases) >= 20
    assert len({c["id"] for c in cases}) == len(cases)
    for c in cases:
        assert c.get("expected") or c.get("expected_status"), c["id"]
        assert c.get("category"), c["id"]


def test_judge_identifier_and_arxiv_version():
    case = {"expected": [{"id_type": "arxiv", "id": "1706.03762"}]}
    assert judge({"status": "resolved", "id_type": "arxiv", "identifier": "1706.03762v7"}, case)
    assert not judge({"status": "resolved", "id_type": "doi", "identifier": "10.65215/r5bs2d54"}, case)
    assert not judge({"status": "ambiguous"}, case)


def test_judge_status_list():
    case = {"expected_status": ["not_found", "ambiguous"]}
    assert judge({"status": "ambiguous"}, case) and not judge({"status": "resolved"}, case)
