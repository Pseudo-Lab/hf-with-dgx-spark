"""Reject missing, abbreviated and inconsistent ranked GPU records."""

import pytest

import index_speed_check as audit


def fixture():
    return {
        "groups": 8192,
        "queries": 16,
        "fp32": 524288,
        "calls": audit.CAPTURE,
        "q": "1" * 64,
        "keys": "2" * 64,
        "hashes": dict.fromkeys((*audit.ARMS, "single"), "3" * 64),
        "times_us": {
            name: [v] * len(audit.ORDERS)
            for name, v in zip(audit.ARMS, (110, 80, 20), strict=True)
        },
    }


def test_crossover():
    assert len(set(audit.cases())) == 36
    assert len(audit.ORDERS) == 18
    for name in audit.ARMS:
        for i in range(3):
            assert sum(row[i] == name for row in audit.ORDERS) == 6
    row = audit.trial(fixture(), 8192, 16)
    assert row["split_ratio"] == 5.5 and row["bmm_ratio"] == 4
    assert row["split_wins"] == len(audit.ORDERS)


@pytest.mark.parametrize(
    "change",
    [
        {"groups": 4096},
        {"queries": 8},
        {"fp32": 1},
        {"q": "x"},
        {"calls": 0},
        {"keys": "c" * 63},
        {"times_us": {}},
        {"hashes": {"single": "3" * 64}},
    ],
)
def test_missing(change):
    with pytest.raises(ValueError):
        audit.trial(fixture() | change, 8192, 16)


@pytest.mark.parametrize("name", audit.ARMS)
def test_distortion(name):
    for flag in (0, float("inf"), -1, None):
        row = fixture()
        row["times_us"][name][0] = flag
        with pytest.raises(ValueError):
            audit.trial(row, 8192, 16)
    row = fixture()
    row["hashes"][name] = "4" * 64
    with pytest.raises(ValueError):
        audit.trial(row, 8192, 16)
