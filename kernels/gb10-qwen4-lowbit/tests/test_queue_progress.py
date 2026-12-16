"""Host-visible queue latency, including ties and answers in completion order."""

import csv
import io
from xml.etree.ElementTree import fromstring

import pytest

import queue_progress as q


def item(pos, first, last):
    return {"position": pos, "first_ns": first * 10**9, "last_ns": last * 10**9}


BASE = [item(1, 1, 6), item(0, 1, 1), item(2, 4, 6)]
NEW = [item(1, 2, 5), item(0, 1, 1), item(2, 3, 7)]
LABELS = [{"correct": True}, {"correct": False}, {"correct": True}]


def test_latency_partition_and_completion_rank():
    v = q.summary(NEW, LABELS)
    assert v["mean_last_s"] == 13 / 3
    assert v["mean_first_s"] == 2 and v["mean_remainder_s"] == 7 / 3
    assert v["correct"] == 2 and v["requests"] == 3
    assert v["last_s_p50"] == 5 and v["correct_s_p50"] == 1
    assert v["correct_s_p95"] == v["last_s_p100"] == 7
    assert q.summary([NEW[0]], LABELS)["correct_s_p90"] is None
    assert q.summary([NEW[1]], LABELS)["mean_remainder_s"] == 0


def test_same_mean_can_hide_offsetting_changes():
    v = q.pairs(BASE, NEW)
    assert v["last_earlier"] == v["last_tied"] == 1
    assert v["first_earlier_last_later"] == v["first_later_last_earlier"] == 1
    assert v["mean_last_saved_s"] == v["mean_first_saved_s"] == 0
    v = q.pairs(BASE, [item(1, 1, 3), *BASE[1:]])
    assert v["mean_remainder_saved_s"] == v["mean_last_saved_s"] == 1
    assert v["mean_first_saved_s"] == 0


@pytest.mark.parametrize("bad", [[], NEW[::-1], NEW[1:], [NEW[0]] * 3])
def test_unpaired_calls_rejected(bad):
    with pytest.raises(ValueError):
        q.pairs(BASE, bad)


@pytest.mark.parametrize(
    "bad", [[], [item(0, 2, 1)], [item(0, 0, 1)], [item(3, 1, 1)], BASE * 2]
)
def test_bad_clock_or_labels_rejected(bad):
    with pytest.raises(ValueError):
        q.summary(bad, LABELS)


def test_step_chart_does_not_interpolate_or_extend_final_event():
    assert q.stairs(BASE, 10**10, 0, 30, 100, 30) == "M0,30H10.00V20.00H60.00V0.00"
    with pytest.raises(ValueError):
        q.stairs(BASE, 10**9, 0, 30, 100, 30)


@pytest.mark.parametrize("idle", [True, False])
def test_pairing_both_orders_and_tasks(idle):
    data = {"runs": []}
    for j, key in enumerate("ABCDDCBA"):
        seq = BASE if key in "AD" else NEW
        seq = seq if j < 4 else seq[::-1]
        data["runs"].append(
            {
                "method": key,
                "step": j,
                "times": {t: {"items": seq} for t in q.check.SPLITS},
            }
        )
    result = q.outputs(data, LABELS, idle=idle)
    assert len(list(csv.DictReader(io.StringIO(result["progress.csv"])))) == 16
    pairs = list(csv.DictReader(io.StringIO(result["latency-change.csv"])))
    assert len(pairs) == 8 and all(p["last_earlier"] == "1" for p in pairs)
    svg = fromstring(result["progress.svg"])
    paths = [x for x in svg.iter() if x.attrib.get("stroke-width") == "2.8"]
    assert len(paths) == 8
    assert "nan" not in result["progress.svg"].lower()


def test_compact_comparison_uses_abba_midpoint():
    runs = []
    for step, key in enumerate("ABBA"):
        seq = (BASE if key == "A" else NEW) if step < 2 else BASE[::-1]
        runs.append(
            {
                "method": key,
                "step": step,
                "times": {t: {"items": seq} for t in q.check.SPLITS},
            }
        )
    data = {"runs": runs}
    result = q.outputs(data, LABELS, idle=False, compact=True)
    assert len(list(csv.DictReader(io.StringIO(result["progress.csv"])))) == 8
    pairs = list(csv.DictReader(io.StringIO(result["latency-change.csv"])))
    assert len(pairs) == 4 and {p["change"] for p in pairs} == {"AB"}
    for row in pairs:
        assert row["last_tied"] == ("3" if row["order"] == "reverse" else "1")
    assert "폭 50 유지" in result["progress.svg"]
    with pytest.raises(ValueError, match="schedule"):
        q.outputs(data, LABELS, idle=False)
    with pytest.raises(ValueError, match="Incompatible"):
        q.outputs(data, LABELS, idle=True, compact=True)
