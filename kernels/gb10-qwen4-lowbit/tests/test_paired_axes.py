"""Conditional contrasts keep all four observations for every prompt."""

import hashlib
from copy import deepcopy
from itertools import product

import pytest

import paired_axes as p


def h(tag):
    return hashlib.sha256(tag.encode()).hexdigest()


def example(i, bit):
    return {
        "task": "kmmlu",
        "row": i,
        "subject": "sample",
        "ids_sha256": h(str(i)),
        "output_sha256": h(str(bit)),
        "correct": bool(bit),
        "length": 2,
        "first": bool(bit),
        "eos": True,
        "letter": "A" if bit else "B",
        "total_ms": 1.0,
    }


def test_all_16_possible_grades():
    rows = [
        [example(i, bit) for bit in bits]
        for i, bits in enumerate(product((0, 1), repeat=4))
    ]
    assert p.patterns(list(zip(*rows, strict=True))) == {
        f"{i:04b}": 1 for i in range(16)
    }
    rows[2][1]["output_sha256"] = rows[2][2]["output_sha256"]
    with pytest.raises(ValueError, match="graded differently"):
        p.patterns(list(zip(*rows, strict=True)))


@pytest.mark.parametrize(
    "cells,expected",
    [
        ((0, 0, 0, 0), (0, 0, 0)),
        ((10, 20, 10, 20), (10, 0, 0)),
        ((30, 20, 50, 40), (-10, 20, 0)),
        ((0, 0, 0, 100), (50, 50, 100)),
        ((0, 100, 100, 0), (0, 0, -200)),
    ],
)
def test_interaction_is_a_difference_of_differences(cells, expected):
    assert tuple(p.interactions(cells, 100).values()) == expected


def docs(monkeypatch):
    labels = [
        {**example(i, i % 2), "subject": subject}
        for subject, count in p.holdout.COUNTS.items()
        for i in range(count)
    ]
    for task in ("ko", "en"):
        for i in range(100):
            record = example(i, i % 2)
            labels.append(dict(record, task=task, tagged=True, last_number=True))
    assert len(labels) == 450
    for i, row in enumerate(labels):
        row["ids_sha256"] = h(str(i))
    monkeypatch.setattr(
        p.holdout, "INPUT_SHA", p.ev.fingerprint([x["ids_sha256"] for x in labels])
    )
    item = {
        "answers": {"results": labels},
        "clocks": [{"total_ns": 1000000} for _ in labels],
    }
    return {key: dict(deepcopy(item), verified=h(key)) for key in p.BLOOMERY}


def test_matching_pairs_and_constant_difference(monkeypatch):
    data = docs(monkeypatch)
    for i in (1, 3):
        branch = data[p.BLOOMERY[i]]
        for row, clock in zip(
            branch["answers"]["results"], branch["clocks"], strict=True
        ):
            row["total_ms"] = 0.5
            clock["total_ns"] = 500000
    result = p.compare(data, p.BLOOMERY, 24)
    assert result["units"] == 350 and result["answers"] == 450
    assert result["correct"] == [225] * 4
    assert result["patterns"] == {"0000": 225, "1111": 225}
    assert all(r["interval_pp"] == [0, 0] for r in result["effects"].values())
    assert [r["gain"] for r in result["pairs"]] == [2, 2, 1, 1, 2]
    assert len(result["tests"]) == 20
    assert all(r["p_holm"] == 1 for r in result["tests"])


@pytest.mark.parametrize(
    "corrupt", ("row", "time", "missing", "order", "translation", "identity")
)
def test_unmatched_cells_or_clocks(monkeypatch, corrupt):
    data = docs(monkeypatch)
    order = p.BLOOMERY
    if corrupt == "order":
        order = order[:3] + (order[1],)
    elif corrupt == "row":
        data[order[1]]["answers"]["results"][1]["row"] += 2
    elif corrupt == "time":
        data[order[3]]["clocks"][33]["total_ns"] += 1
    elif corrupt == "missing":
        data.pop(order[2])
    else:
        for v in data.values():
            record = v["answers"]["results"][-1]
            if corrupt == "identity":
                record["ids_sha256"] = h("new")
            else:
                record["row"] = 201
    with pytest.raises(ValueError):
        p.compare(data, order, 2)
