"""The second evaluation removes repeated questions before model selection."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import final_summary
import holdout


def test_draw_uses_prompt_not_row_number():
    q = SimpleNamespace(LETTERS="ABCD")

    def unique(i):
        return {"question": str(i), **dict.fromkeys(q.LETTERS, "?")}

    rows = [unique(i) for i in range(60)]
    rows[12] = unique("１ １")
    used = set()
    chosen = holdout.unique_draw(rows, range(50), range(60), used, "math", q)
    assert len(set(used)) == len(chosen) == holdout.COUNTS["math"] == 54
    assert 11 in dict(chosen) and 12 not in dict(chosen)
    assert sum(holdout.COUNTS.values()) == 250
    with pytest.raises(ValueError, match="Insufficient unique"):
        holdout.unique_draw(rows, range(50), range(60), used, "math", q)


def test_bilingual_pairs_are_matched_by_id():
    rows = [
        {"row": i, "task": k, "correct": i % factor == 0}
        for k, factor in (("ko", 2), ("en", 3))
        for i in range(100)
    ]
    paired = final_summary.bilingual(rows)
    assert sum(r["correct"] for r in paired) == 17
    assert sum(r["neither"] for r in paired) == 33
    assert all(sum(row.values()) == 1 for row in paired)
    with pytest.raises(ValueError, match="Missing translation"):
        final_summary.bilingual(rows[1:])


def cost_rows():
    """One wrong value, one malformed answer and one truncated generation."""
    good = [
        {
            "task": "ko",
            "ids_sha256": str(i),
            "length": 10,
            "eos": True,
            "correct": True,
            "tagged": True,
        }
        for i in range(4)
    ]
    rows = [dict(row, correct=i == 0) for i, row in enumerate(good)]
    rows[2]["tagged"] = False
    rows[3].update(length=20, eos=False, tagged=False)
    return rows, good


def test_charge_all_tokens_to_correct_outputs():
    rows, base = cost_rows()
    result = final_summary.per_task(rows, base, 1.5)
    assert (
        result["errors"] == result["lost"] == {"truncated": 1, "format": 1, "answer": 1}
    )
    assert result["tokens_per_correct"] == 50
    assert result["seconds_per_correct"] == 1.5
    assert result["cost_ratio"] == 5
    assert result["length_ratio"] == 1.25
    rows[0]["correct"] = False
    result = final_summary.per_task(rows, base, 1.5)
    assert (
        result["cost_ratio"]
        is result["tokens_per_correct"]
        is result["seconds_per_correct"]
        is None
    )
    with pytest.raises(ValueError, match="Unpaired"):
        final_summary.per_task(rows, base[::-1], 1.5)


def test_graded_letter_can_precede_truncation():
    rows, base = cost_rows()
    for row in base + rows:
        row.update(task="kmmlu", letter="B" if row["tagged"] else "other")
    rows[0]["eos"] = False
    base[2]["correct"] = False
    result = final_summary.per_task(rows, base, 2.0)
    assert result["errors"] == {"truncated": 1, "format": 1, "answer": 1}
    assert result["lost"] == {"truncated": 1, "format": 0, "answer": 1}
    assert result["cost_ratio"] == 3.75
