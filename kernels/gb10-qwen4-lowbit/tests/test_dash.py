"""Keep the reference separate and reject incomplete or impossible histories."""

import csv
import io

import pytest

import dash_check as d
import dash_inputs


def test_source_and_order(tmp_path):
    src = tmp_path / "llmPrompts.js"
    src.write_text("throw new Error()")
    with pytest.raises(ValueError, match="sparkDash"):
        dash_inputs.prompts(src)
    for k, v in dash_inputs.LOCAL.items():
        assert dash_inputs.digest(v) == dash_inputs.SHA[k]
    assert d.order(True) == ["reference"] * 3
    assert d.order(False) == ["mtp", "reuse", "reuse", "mtp", "mtp", "reuse"]


def test_verified_bonus_and_copy_accounting():
    rows = [[7, 7, 7, 0], [7, 7, 7, 0], [6, 6, 4, 5]]
    x = d.events(rows, 22, 100, "reuse")
    assert x["neural_steps"] == 15 and x["copied"] == 5 and x["copied_matches"] == 3
    assert x["matched"] == 18 and x["copy_blocks"] == 1
    y = d.events([[5, 4, 4, 0]], 7, 7, "mtp")
    assert y["neural_steps"] == 5 and y["blocks"] == 1
    assert d.events([], 7, 7, "reference")["blocks"] == 0


@pytest.mark.parametrize(
    "rows,n,limit,variant",
    [
        ([[4, 4, 4, 3]], 6, 10, "reuse"),
        ([[1, 1, 0, 0]], 2, 2, "mtp"),
        ([[2, 1, 1, 0]], 3, 3, "mtp"),
        ([[3, 3, 4, 0]], 6, 8, "mtp"),
        ([[3, 1, 1, 0]], 3, 8, "mtp"),
        ([[4, 4, 1, 0]], 5, 8, "mtp"),
        ([[1, 1, 0, 0]], 2, 10, "reference"),
        ([[1, 1, True, 0]], 3, 8, "mtp"),
        ([[7, 7, 7, 0], [7, 7, 7, 0], [6, 6, 4, 5]], 22, 100, "mtp"),
    ],
)
def test_invalid_events(rows, n, limit, variant):
    with pytest.raises(ValueError):
        d.events(rows, n, limit, variant)


def test_median_excludes_first_token():
    sets = []
    for delay in (1, 3, 2):
        sample = {
            "tokens": 3,
            "first_ns": 100_000_000,
            "last_ns": 100_000_000 + delay * 10**9,
            "total_ns": (delay + 2) * 10**9,
            "events": [],
        }
        sets.append(
            {"method": "reference", "samples": {t: sample for t in dash_inputs.LIMITS}}
        )
    txt = d.table({"mode": "reference", "runs": sets})
    rows = list(csv.DictReader(io.StringIO(txt)))
    assert list(dash_inputs.LIMITS) == [r["task"] for r in rows]
    for row in rows:
        assert float(row["decode_median"]) == 1.0 and float(row["wall_tok_s"]) == 0.75


def test_wide_protocol_and_copy_lengths():
    plan = d.order(False, wide=True)
    assert len(plan) == 12
    for method in ("mtp", "reuse", "wide"):
        assert plan.count(method) == 4
        assert sum(i for i, item in enumerate(plan) if item == method) == 22
    with pytest.raises(ValueError):
        d.order(True, wide=True)
    four = [[7, 7, 7, 0]] * 3 + [[15, 15, 10, 14]]
    stats = d.events(four, 36, 42, "wide")
    assert stats["copied_matches"] == 9 and stats["neural_steps"] == 22
    for method in ("mtp", "reuse", "reference"):
        with pytest.raises(ValueError):
            d.events(four, 36, 42, method)
    for event in [
        [15, 15, 10, 0],
        [11, 11, 10, 10],
        [15, 14, 10, 14],
        [15, 15, 10, 13],
    ]:
        with pytest.raises(ValueError):
            d.events([*four[:3], event], 36, 42, "wide")
    with pytest.raises(ValueError):
        d.events(four[1:], 28, 42, "wide")
    with pytest.raises(ValueError):
        d.events(four, 36, 40, "wide")
