"""Ensure every duration, paired order and unchanged answer stays accountable."""

from xml.etree import ElementTree

import pytest
import w3_compare as compare
import w3_compare_chart as chart


def examples():
    labels = [
        {
            "task": "kmmlu",
            "subject": "test",
            "row": i,
            "correct": i < 2,
            "ids_sha256": str(i),
            "output_sha256": str(i),
        }
        for i in range(3)
    ]
    alt = [
        dict(r, correct=i > 0, output_sha256=str(i if i == 1 else i + 1))
        for i, r in enumerate(labels)
    ]
    return (labels, [5, 3, 12]), (alt, [7, 2, 1])


def test_paired_gain():
    x, y = examples()
    report = compare.compare(x, y, [(2, 20), (0, 20)], [(2, 10), (1, 10)])
    assert report["matches"] == 1
    assert report["gain"] == 2 and report["gain_interval"] == [2, 2]
    assert report["undefined"] == 1
    assert report["gained"] == report["lost"] == 1
    assert report["delta_pp"] == 0
    assert report["faster"] == 2


def test_no_denominator_or_order_change():
    x, y = examples()
    with pytest.raises(ValueError, match="order"):
        compare.compare(x, (y[0][::-1], y[1]), [], [])
    with pytest.raises(ValueError, match="positive"):
        compare.compare(x, (y[0], [7, 0, 1]), [], [])
    with pytest.raises(ValueError, match="replicates"):
        compare.compare(x, y, [(2, 20)], [(0, 10)])
    with pytest.raises(ValueError):
        compare.compare(x, y, [(2, 20)], [])


def test_task_family():
    assert len(compare.PAIRS) == len(set(compare.PAIRS)) == 14
    for peer in compare.paired.PEERS:
        assert all((peer, c) in compare.PAIRS for c in compare.CACHES)


def test_chart():
    data = {
        name: {
            "all": {
                "questions": 450,
                "correct": 307,
                "matching_sequences": 151,
                "seconds_per_correct": 1,
                "correct_per_minute": 60,
            }
        }
        for name in compare.NAMES
    }
    svg = chart.render(data, compare.NAMES)
    ElementTree.fromstring(svg)
    assert all(name in svg for name in compare.NAMES.values())
    assert svg.count(">307<") == 9
    data["ring-mid"]["all"]["questions"] = 449
    with pytest.raises(ValueError, match="Missing questions"):
        chart.render(data, compare.NAMES)
