"""Recompute each change from its own paired run, including slowdowns."""

import csv
import sys
from pathlib import Path
from xml.etree import ElementTree

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dash_chart as chart


def test_original_prompt_rates():
    measurements = []
    for source, a, b, _, _ in chart.PAIRS:
        path = chart.ROOT / (source + ".csv")
        if not path.exists():
            pytest.skip("Needs the published dash crossover rows")
        with path.open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        expected = chart.paired(rows, a, b)
        assert chart.paired(rows[::-1], a, b) == expected
        for bad in (
            rows[:-1],
            rows + rows[-1:],
            rows[:-1] + [dict(rows[-1], hi="inf")],
            rows[:-1] + [dict(rows[-1], tokens="1")],
        ):
            with pytest.raises(ValueError):
                chart.paired(bad, a, b)
        measurements.append(expected)
    assert measurements[1][0][0] != measurements[0][0][1]
    assert measurements[2][1][2] < 0
    image = chart.svg(measurements)
    doc = ElementTree.fromstring(image)
    assert doc.attrib["role"] == "img"
    for row in measurements:
        for before, after, _ in row:
            assert f"{before:.2f} → {after:.2f}" in image
