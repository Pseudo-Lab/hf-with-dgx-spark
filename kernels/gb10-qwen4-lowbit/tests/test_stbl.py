"""Check the token bridge without loading a model, CUDA or any external engine."""

from types import SimpleNamespace

import pytest

import engines
import stbl_build as build
import stbl_check as check
import stbl_driver as driver
import stbl_run as run


def prompt(n=5):
    ids = [1, 2, 3]
    return {"ids": ids, "ids_sha256": engines.digest(ids), "n": n}


def rpc():
    return {
        "ids": [10, 11, 12, 13, 248046],
        "total_ns": 110,
        "ttft_ns": 30,
        "decode_ns": 80,
        "rounds": 2,
        "plain": 0,
        "speculative": 2,
        "accepted": 2,
        "drafted": 4,
        "hits": 111,
        "misses": 0,
        "leaves": 0,
        "adopted": 0,
        "mode": "mtp",
        "limit": 5,
        "prompt_tokens": 3,
        "width": [0, 0, 0, 2, 0, 0, 0, 0, 0],
    }


class Cost:
    @staticmethod
    def fit():
        return 0.1, 0.05

    @staticmethod
    def add(width, elapsed):
        assert width == 3 and elapsed >= 0


def test_rollback_recovers_first_miss_and_stops_at_eos():
    actions = []

    def propose(m, token, ids, scores, *args):
        ids[0], ids[1] = {10: (11, 99), 12: (13, 248046)}[token]
        return 2

    def step(m, tokens, width, logits, actual):
        assert width == 3 and logits is None
        actual[0], actual[1], actual[2] = {
            (10, 11, 99): (11, 12, 87),
            (12, 13, 248046): (13, 248046, 78),
        }[tuple(tokens)]
        return 0

    lib = SimpleNamespace(
        stbl_reset=lambda m: actions.append("reset"),
        stbl_stats=lambda *a: None,
        stbl_prefill=lambda m, x, n, y: 10,
        stbl_step_n=step,
        stbl_draft_auto=propose,
        stbl_draft_leaf=lambda *a: 0,
        stbl_rollback_path=lambda m, *a: actions.append(a) or 0,
    )
    row = prompt(20)
    got, m = run.parse(driver.request(lib, None, row, True, Cost), "mtp", row)
    assert actions == ["reset", (2, 0, 1, 12), (2, 0, 2, -1)]
    assert got["output"] == rpc()["ids"]
    assert m["eos"] and m["accepted"] == 2 and m["width"] == rpc()["width"]


def test_plain_stops_immediately():
    row = prompt(5)
    lib = SimpleNamespace(
        stbl_reset=lambda m: None,
        stbl_stats=lambda *a: None,
        stbl_prefill=lambda *a: 248044,
    )
    result = driver.request(lib, None, row, False, None)
    got, m = run.parse(result, "base", row)
    assert got["output"] == [248044] and m["rounds"] == 0 and m["accepted"] == 0


@pytest.mark.parametrize(
    "key,bad",
    [
        ("mode", "base"),
        ("ttft_ns", 0),
        ("total_ns", 111),
        ("decode_ns", -2),
        ("accepted", 3),
        ("drafted", 5),
        ("plain", True),
        ("hits", -1),
        ("adopted", 1),
        ("speculative", 1),
        ("limit", 6),
        ("prompt_tokens", 4),
        ("rounds", 3),
        ("leaves", 1),
        ("width", [0, 0, 1, 1, 0, 0, 0, 0, 0]),
        ("width", [0, 0, 2]),
        ("width", [True, 0, 0, 2, 0, 0, 0, 0, 0]),
        ("ids", [1, 248044, 23, 22, 13]),
        ("ids", [1, 2]),
        ("ids", [248320, 2, 3, 4, 5]),
    ],
)
def test_malformed_response(key, bad):
    with pytest.raises(ValueError):
        run.parse(dict(rpc(), **{key: bad}), "mtp", prompt())


@pytest.mark.parametrize(
    "row",
    [
        {"ids": [-1], "n": 5},
        {"ids": [True], "n": 1},
        {"ids": [], "n": 5},
        {"ids": [1], "n": 513},
        {"ids": [1], "n": False},
        {"ids": [1] * 4090, "n": 1},
    ],
)
def test_bad_request_before_cuda(row):
    with pytest.raises(ValueError):
        driver.request(None, None, row, False, None)


def test_clocks_and_shares():
    sample, m = run.parse(rpc(), "mtp", prompt())
    assert m["output_sha256"] == engines.digest(sample["output"])
    s = check.stats([m])
    assert s["wall_tok_s"] == 5e9 / 110
    assert s["engine_decode_tok_s"] == 4e9 / 80
    with pytest.raises(ValueError):
        check.meter(dict(m, mode="base"), "base", prompt(), 5)
    with pytest.raises(ValueError):
        check.meter(dict(m, eos=1), "mtp", prompt(), 5)


def test_checkpoints(tmp_path):
    p = tmp_path / "a"
    p.write_bytes(b"abc")
    before = build.stamp(tmp_path, ["a"])
    p.rename(tmp_path / "b")
    p.write_bytes(b"xyz")
    assert build.stamp(tmp_path, ["a"]) != before
    with pytest.raises(ValueError):
        check.settings({"build": {}, "files": {}, "original": {}}, "base")
    assert len(build.ARTIFACTS) == 46
