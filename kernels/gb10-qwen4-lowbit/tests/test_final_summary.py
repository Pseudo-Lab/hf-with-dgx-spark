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
