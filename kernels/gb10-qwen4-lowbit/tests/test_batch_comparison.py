"""Mutation tests for the cross-trial figure. No model or GPU needed."""

import copy
import xml.etree.ElementTree as ET

import pytest

import batch_comparison as chart


def test_comparison():
    root = chart.wide.OUT
    rows = chart.read(root)
    assert len(rows) == len(chart.CASES) * len(chart.METRICS)
    ET.fromstring(chart.render(rows))
    for row in rows:
        direction = (
            -1 if row["metric"].endswith("_s") and "tok" not in row["metric"] else 1
        )
        assert row["benefit_pct"] == direction * row["change_pct"]
    assert rows[0]["b"] > rows[0]["a"]
    assert rows[1]["b"] < rows[1]["a"]


def test_no_swapped_reference_or_arms():
    root = chart.wide.OUT
    refs = [
        chart.valid(root.parent / name / "reference.json")
        for name in ("many", "batch128")
    ]
    data = chart.valid(root / "screen.json")

    def compare(d, refs):
        chart.paired(d, "panel", 8, 32, refs)

    compare(data, refs)
    with pytest.raises(ValueError):
        compare(data, refs[::-1])
    for key, bad in (
        ("panel", 32),
        ("panel", 8.0),
        ("setup_s", float("inf")),
        ("step", 1),
        ("full", "0" * 64),
    ):
        d = copy.deepcopy(data)
        d["runs"][0][key] = bad
        with pytest.raises(ValueError):
            compare(d, refs)
    for key in ("output_sha256", "requests"):
        d = copy.deepcopy(data)
        d["runs"][2]["timed"][0][key].reverse()
        with pytest.raises(ValueError):
            compare(d, refs)
