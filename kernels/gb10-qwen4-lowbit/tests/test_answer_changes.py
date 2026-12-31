"""Check ID-level and grade-level counts separately in the 450-call aggregate."""

import xml.etree.ElementTree as etree

import pytest

import answer_changes as plot


@pytest.fixture
def records():
    tests = {"input_sha256": plot.holdout.INPUT_SHA, "records": {}, "contrasts": []}
    flow = {"sources": {}, "transitions": []}
    for i, name in enumerate(plot.LABELS):
        for task, n in plot.COUNTS.items():
            row = {
                "baseline": "reference",
                "candidate": name,
                "n": n,
                "gained": 2 * i,
                "lost": 3 * i,
            }
            tests["contrasts"].append(
                {**row, "old_correct": 60, "new_correct": 60 - i, "metric": task}
            )
            flow["transitions"].append(
                {
                    **row,
                    "same_output": n - 8 * i,
                    "changed_both_right": i,
                    "changed_both_wrong": 2 * i,
                    "task": task,
                }
            )
        tests["contrasts"].append(
            {"baseline": "reference", "candidate": name, "metric": "both"}
        )
    return tests, flow


def test_pair_partition(records):
    data = plot.totals(*records)
    key = list(plot.LABELS)[1]
    assert data[key] == {
        "reference_correct": 180,
        "correct": 177,
        "same_output": 426,
        "changed_both_right": 3,
        "changed_both_wrong": 6,
        "lost": 9,
        "gained": 6,
    }
    text = plot.table(data)
    assert len(text.splitlines()) == 11
    assert "-3" in plot.draw(data)
    assert len(etree.fromstring(plot.draw(data)).findall(".//{*}title")) == 1


@pytest.mark.parametrize("field", ("new_correct", "old_correct", "gained", "lost", "n"))
def test_disagreement(records, field):
    tests, _ = records
    tests["contrasts"][4][field] += 1
    with pytest.raises(ValueError):
        plot.totals(*records)


def test_identity_changed(records):
    _, flow = records
    sample = flow["transitions"][0]
    sample["same_output"] -= 1
    sample["changed_both_right"] += 1
    with pytest.raises(ValueError, match="lossless"):
        plot.totals(*records)


def test_duplicate_transition(records):
    _, flow = records
    flow["transitions"].append(flow["transitions"][0])
    with pytest.raises(ValueError, match="Repeated"):
        plot.totals(*records)


def test_task_swap(records):
    _, flow = records
    flow["transitions"].pop()
    with pytest.raises(ValueError, match="Missing"):
        plot.totals(*records)
