"""Pair by question before interpreting throughput or classifying the frontier."""

import json
import sys
from copy import deepcopy
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matchup as m


def stock():
    return m.ev.read(m.ROOT / "public-reference.json")["public"]


def test_no_id_claim_for_text_only():
    original = stock()
    copy = deepcopy(original)
    for x in copy["samples"]:
        x["text_sha256"] = x.pop("output_sha256")
    assert m.compare_rows(original, copy)["same_ids"] is None
    copy["samples"][1]["output_sha256"] = copy["samples"][1]["text_sha256"]
    with pytest.raises(ValueError):
        m.compare_rows(original, copy)


@pytest.mark.parametrize("field", m.IDS)
def test_corrupt_identity(field):
    original = stock()
    copy = deepcopy(original)
    copy["samples"][21][field] = "changed"
    with pytest.raises(ValueError):
        m.compare_rows(original, copy)


def test_grouped_pairs_preserve_equal_cases_and_tokens():
    source = stock()
    same = m.compare_rows(source, source)
    assert (
        same["same_ids"] == 24
        and sum(t["samples"] for t in same["tasks"].values()) == 24
    )
    varied = deepcopy(source)
    for slot, rate in ((0, 4.0), (12, 2.25)):
        varied["samples"][slot]["decode_tok_s"] *= rate
    varied["samples"][0]["output_sha256"] = "a" * 64
    assert m.compare_rows(source, varied)["same_ids"] == 23
    speed = m.paired(varied, source)["decode_tok_s"]
    assert speed["wins"] == 1 and speed["ties"] == 11
    assert speed["by_prompt"][0] == pytest.approx(3.0)
    assert speed["median"] == 1.0 and speed["omit_one"] == [1.0, 1.0]


def test_no_dominance_if_one_dimension_improves():
    def r(w, k, j):
        return {"wall": w, "kmmlu": k, "json": j}

    rows = {
        "a": r(12, 123, 22),
        "b": r(13, 123, 21),
        "c": r(12, 123, 22),
        "d": r(11, 122, 21),
    }
    m.envelope(rows)
    assert rows["d"]["dominated_by"] == ["a", "b", "c"]
    assert all(not rows[k]["dominated_by"] for k in ("a", "b", "c"))


def test_report_keeps_all_pairs_and_modes():
    data = m.collect()
    assert json.loads(m.encoded(data)) == data
    assert all(
        set(refs) == set(data["modes"]) - {name}
        for name, refs in data["comparisons"].items()
    )
    for row in data["modes"].values():
        if row["kind"] == "original":
            assert row["same_ids"] == 24
