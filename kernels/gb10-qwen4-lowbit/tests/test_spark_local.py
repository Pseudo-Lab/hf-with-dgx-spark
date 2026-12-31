"""Reject changed public inputs, capped outputs and batch timelines without CUDA."""

from copy import deepcopy

import pytest

import spark_local_check as local


def test_levels():
    keys = [(n, t, j) for n, t, s in local.waves() for j in range(s.start, s.stop)]
    assert len(keys) == 45 and [v[2] for v in keys] == list(range(45))
    public = local.peers()
    assert len(public) == 16 and local.TARGET in public
    assert len({tuple(local.lengths(v)) for v in public.values()}) == 1
    assert len(local.lengths(public[local.TARGET])) == 45
    with pytest.raises(ValueError):
        local.manifest([])


def example():
    control = [{"tokens": 2, "output": "01" * 32}, {"tokens": 1, "output": "02" * 32}]
    d = {
        "ns": 10,
        "steps": 1,
        "events": [
            {
                "slot": 0,
                "start_ns": 1,
                "first_ns": 5,
                "last_ns": 9,
                "first_step": 0,
                "last_step": 1,
                **control[0],
            },
            {
                "slot": 1,
                "start_ns": 2,
                "first_ns": 5,
                "last_ns": 5,
                "first_step": 0,
                "last_step": 0,
                **control[1],
            },
        ],
    }
    return d, control


def test_timeline():
    d, c = example()
    local.times(d, c)
    for j, k, v in [
        (0, "last_ns", 11),
        (1, "slot", 0),
        (1, "output", c[0]["output"]),
        (0, "start_ns", -1),
        (0, "last_step", 0),
        (0, "first_ns", 4),
        (0, "tokens", 1),
        (1, "last_ns", 7),
    ]:
        b = deepcopy(d)
        b["events"][j][k] = v
        with pytest.raises(ValueError):
            local.times(b, c)


def test_answer_length():
    with pytest.raises(ValueError, match="end of answer"):
        local.proof({}, {"tokens": 255, "eos": False})
    with pytest.raises(ValueError, match="end of answer"):
        local.proof({}, {"tokens": 257, "eos": True})


def test_compare():
    a = {
        "profile": "ring-mid",
        "serial": [{"tokens": 2, "output": "a", "logits": "1"}],
        "inputs": [4],
    }
    b = deepcopy(a)
    b["serial"][0]["logits"] = "2"
    assert local.compare(b, a)["same_ids"] == 1
    b["profile"] = local.fidelity.EXACT
    with pytest.raises(ValueError, match="native BF16"):
        local.compare(b, a)


def test_median_and_pool():
    data = {
        "rounds": [
            {
                "width": n,
                "timed": {
                    "ns": t * 10**9,
                    "events": [{"tokens": 60, "first_ns": 10**8}] * n,
                },
            }
            for n in (1, 2, 4, 8)
            for t in (1, 2, 6)
        ]
    }
    result = local.summary(data)["8"]
    assert result["median"] == 240 and result["pooled"] == 160
    assert result["first_s"] == 0.1 and result["tokens"] == 1440
