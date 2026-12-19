"""CPU-only regression cases for sparse prefill dispatch and paired measurements."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import front_check as f
import long_check as long


def fixture():
    # 8 experts receive all 96 tokens. Move 24 of the 768 routes into
    # another expert to exercise both intermediate projection queues.
    n = 96
    hist = [n] * 7 + [72, 24] + [0] * 247
    phases = []
    queues = ["mid_up", "wide_up", "mid_down"]
    for name in ("experts", *queues, "fanout_mix"):
        phases.append(
            {
                "phase": name,
                "output": "f" * 64,
                "shots": [
                    {
                        "method": k,
                        "ms": 1.25 if k == "rust" else 2.5,
                        "peak_bytes": n * 4096,
                    }
                    for i in range(f.ROUNDS)
                    for k in f.order(i)
                ],
            }
        )
    return n, {
        "layer": 11,
        "histogram": hist,
        "calls": [*queues, "routed"],
        "inputs": ["3" * 64] * 3,
        "phases": phases,
    }


def test_table():
    n, row = fixture()
    f.validate_layer(row, n)
    data = {"cases": [{"length": n, "layers": [row]}]}
    assert len(f.table(data).splitlines()) == 6
    for r in f.records(data):
        assert (r["ratio"], r["wins"]) == (2.0, 8)


@pytest.mark.parametrize(
    "change",
    [
        "count",
        "repeat",
        "queue",
        "phase",
        "nan",
        "hash",
        "memory",
        "pair",
        "order",
        "output",
    ],
)
def test_reject_changes(change):
    n, row = fixture()
    phase = row["phases"][0]
    shots = phase["shots"]
    if change == "count":
        row["histogram"][64] = 1
    if change == "repeat":
        row["histogram"][0] += 1
        row["histogram"][1] -= 1
    if change == "queue":
        row["calls"].reverse()
    if change == "phase":
        row["phases"].pop()
    if change == "nan":
        shots[0]["ms"] = float("nan")
    if change == "hash":
        row["inputs"].pop()
    if change == "memory":
        shots[1]["peak_bytes"] = 0
    if change == "pair":
        shots.pop()
    if change == "order":
        shots[:2] = reversed(shots[:2])
    if change == "output":
        phase["output"] = "edited"
    with pytest.raises(ValueError):
        f.validate_layer(row, n)


@pytest.mark.parametrize(
    "n,expected",
    [
        (16, []),
        (17, ["mid_up", "mid_down"]),
        (32, ["mid_up", "mid_down"]),
        (33, ["mid_up"]),
        (80, ["mid_up"]),
        (81, ["wide_up"]),
        (8192, ["wide_up"]),
        (8193, []),
    ],
)
def test_queues(n, expected):
    assert f.calls([n] * 8 + [0] * 248, n) == expected


def test_pairing_and_fallback():
    assert long.control("plain") == "ordered"
    assert long.control("rust-mtauto") == "prior_front"
    assert long.control("dfauto") == "separate"
    assert long.control("mtp2") == "cutlass"
    assert long.control("reference") is None
    fused = {"equations": 30, "solve": 30, "attend": 10}
    long.kernel_counts({}, "reference", 32768)
    long.kernel_counts({}, "plain", 255)
    long.kernel_counts({"equations": 30, "solve": 30}, "plain", 32768)
    long.kernel_counts({"equations": 30, "solve": 30}, "mtp2", 32768, True)
    long.kernel_counts({"attend": 10}, "dfauto", 32768, True)
    for method in ("mtp2", "dfauto", "rust-mtauto"):
        long.kernel_counts(fused, method, 32768)
        long.kernel_counts({"equations": 30, "solve": 30}, method, 2048)
        with pytest.raises(ValueError):
            long.kernel_counts({"equations": 30, "attend": 9}, method, 2049)
    with pytest.raises(ValueError):
        long.kernel_counts(fused, "plain", 32768)
    mode = "rust-mtauto"
    sample = {"routed": 40, "residual": 80}
    long.front_counts(sample, mode, 32768)
    long.front_counts({}, mode, 32768, True)
    long.front_counts({}, mode, 1)
    long.front_counts(dict(sample, wide_up=30), mode, 8192)
    for counts, n, prior in [
        (dict(sample, wide_up=30), 8193, False),
        (dict(sample, routed=39), 847, False),
        (dict(sample, residual=79), 847, False),
        (dict(sample, mid_down=41), 32, False),
        (dict(sample, mid_down=True), 32, False),
        (sample, 65, True),
        (sample, 12, False),
        ({}, 3969, False),
    ]:
        with pytest.raises(ValueError):
            long.front_counts(counts, mode, n, prior)


@pytest.mark.parametrize("n", [3969, 8065, 16257, 32641])
def test_rotated_control(n):
    assert long.order(0, n, "reference") == ("main",)
    assert long.order(0, n, "dfauto") == long.order(1, n, "dfauto")[::-1]
    rotation = [long.order(i, n, "mtp2") for i in range(3)]
    for triple in [*rotation, *zip(*rotation, strict=True)]:
        assert set(triple) == {"main", "prefix", "decode"}


def test_decode_graph_replay():
    n = 32641
    base = {"front": {}, "kernels": {"attend": 10}, "selectors": ["triangle"] * 10}
    trace = {"output_sha256": "b" * 64}
    shots = [
        dict(
            base,
            **trace,
            matched=[1, 0, 1],
            checked=[[2, 0, 1], [2, 2, 1]],
            single_steps=1,
            output_tokens=6,
            ttft_ms=10500,
            decode_tok_s=40,
            total_ms=10625,
            run=i,
            order=3 * i + long.order(i, n, "mtp2").index("decode"),
        )
        for i in range(3)
    ]
    row = dict(
        base,
        trace=trace,
        timed=[s.copy() for s in shots],
        previous_decode=shots,
        decode_queries=3,
        decode_trace=long.ev.fingerprint(trace),
    )
    long.verification_control(row, "mtp2", n, 6)
    for key, new in [
        ("checked", [[2, 1, 2]]),
        ("matched", [0, 2, 0]),
        ("single_steps", 2),
        ("kernels", {}),
        ("selectors", []),
        ("order", 10),
        ("output_sha256", "a" * 64),
        ("decode_tok_s", 30),
    ]:
        with pytest.raises(ValueError):
            broken = dict(
                row, previous_decode=[dict(shots[0], **{key: new}), *shots[1:]]
            )
            long.verification_control(broken, "mtp2", n, 6)
    for new in [
        dict(row, decode_queries=4),
        dict(row, decode_trace="c" * 64),
        dict(row, previous_decode=shots[:2]),
        {},
    ]:
        with pytest.raises(ValueError):
            long.verification_control(new, "mtp2", n, 6)
    with pytest.raises(ValueError):
        long.verification_control(row, "dfauto", n, 6)
