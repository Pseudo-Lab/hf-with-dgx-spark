"""Frozen text subset, two scores, independent answers and request clocks."""

import json
from hashlib import sha256
from struct import pack

import pytest

import biltiq_check as check
import biltiq_peer as peer
import biltiq_weights as weights


@pytest.mark.parametrize(
    ("text", "gold", "expected"),
    [
        ("3 apples\n#### $2,100.00.", "2100", [True, True]),
        ("####-3####", "-3", [True, True]),
        ("####-3\nnot certain", "-3", [False, True]),
        ("answer 120\n####", "120", [False, True]),
        ("#### $0.05", "5", [False, False]),
        ("#### 2\n#### 3", "2", [False, False]),
        ("one", "1", [False, False]),
        ("#### 0", "0", [True, True]),
    ],
)
def test_math(text, gold, expected):
    case = peer.GSM[0]
    info = peer.assess(case, text)
    assert peer.grade(case, info, gold) == expected
    assert info["text"] == sha256(text.encode()).hexdigest()
    assert "reply" not in info


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ('{"units":3,"delivery_date":null}', [True, True]),
        ('```json\n{"delivery_date":null,"units":3.0}\n```', [True, False]),
        ('```\n{"delivery_date":null,"units":3}\n```', [True, False]),
        ('{"units":3,"delivery_date":"null"}', [False, False]),
        ("[3,null]", [False, False]),
        ('{"units":3,"delivery_date":null} Text', [False, False]),
        ('{"units":3}', [False, False]),
        ('{"units":NaN}', [False, False]),
    ],
)
def test_object(body, expected):
    case = peer.ORDERS[0]
    label = check.ev.fingerprint({"units": 3, "delivery_date": None})
    assert peer.grade(case, peer.assess(case, body), label) == expected


def test_chart():
    c = peer.CHARTS[2]
    assert peer.grade(c, peer.assess(c, " North...  "), peer.string_hash("North")) == [
        True,
        True,
    ]
    with pytest.raises(ValueError):
        peer.limit(c)


def test_sample():
    assert len(peer.SUBSET) == 56
    assert sorted(peer.OVERLAP) == sorted(
        "gsm8k-" + str(i) for i in (384, 197, 1139, 468, 1077, 89)
    )
    assert len(check.GROUPS["nonoverlap"]) == 50
    assert len(check.orders("reference")) == 1
    for profile in check.PROFILES[1:]:
        first, last = check.orders(profile)
        assert first == last[::-1] == peer.SUBSET
    assert list(map(peer.limit, peer.SUBSET)) == [1536] * 40 + [100] * 16


def test_pair():
    text = dict.fromkeys(peer.SUBSET, "x")
    initial = dict.fromkeys(peer.SUBSET, False)
    gain = {**initial, **dict.fromkeys(peer.GSM[:6], True)}
    r = check.paired(initial, gain, text, text)
    assert r["lost"] == [] and r["gained"] == peer.GSM[:6]
    assert r["same_text"] == 56 and r["exact_mcnemar_p"] == pytest.approx(1 / 32)
    assert check.paired(gain, gain, text, text)["exact_mcnemar_p"] == 1.0


def test_stats():
    a, b = peer.GSM[:2]
    rows = [
        {"case": a, "tokens": 11, "first_s": 1, "total_s": 3},
        {"case": b, "tokens": 21, "first_s": 2, "total_s": 4},
    ]
    s = check.stats(rows, [a, b], {a: 1, b: 0})
    assert s["median_decode"] == 7.5
    assert s["all"] == 32 / 7 and s["ttft_ms"] == 1500
    assert s["correct_min"] == 60 / 7
    with pytest.raises(ValueError):
        check.stats(rows, peer.GSM, {a: 1, b: 0})


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("tokens", True),
        ("first_ns", 0),
        ("last_ns", 8),
        ("total_ns", 3),
        ("events", [[1, 1, 0, 0]]),
        ("case", "unknown"),
        ("cache", "0" * 64),
    ],
)
def test_timer(key, value):
    ref = {"case": peer.GSM[0], "tokens": 2, "output": "0" * 64}
    data = {
        **ref,
        "first_ns": 1,
        "last_ns": 4,
        "total_ns": 5,
        "events": [],
        "cache": None,
    }
    assert check.sample(data, ref, True)["total_s"] == 5e-9
    with pytest.raises(ValueError):
        check.sample({**data, key: value}, ref, True)


def test_private(tmp_path):
    key = peer.GSM[0]
    text = "#### 22"
    path = tmp_path / "sample.json"
    path.write_text(json.dumps([{"case": key, "reply": text, "ids": [1, 2]}]))
    row = {
        "case": key,
        "tokens": 2,
        "answer": peer.assess(key, text),
        "output": peer.string_hash("[1, 2]"),
    }
    check.regrade(tmp_path, "sample", [row])
    for k, v in (
        ("output", "1" * 64),
        ("tokens", 1),
        ("answer", peer.assess(key, "#### 21")),
    ):
        with pytest.raises(ValueError):
            check.regrade(tmp_path, "sample", [{**row, k: v}])


@pytest.mark.parametrize(
    "bad",
    [
        "offset",
        "type",
        "shape",
        "payload",
        "truncated",
        "trailing",
        "index",
        "hash",
        "length",
        None,
    ],
)
def test_tensor_file(tmp_path, bad):
    d = {"data_offsets": [0, 4], "shape": [2], "dtype": "BF16"}
    if bad == "offset":
        d["data_offsets"] = [1, 5]
    if bad == "type":
        d["dtype"] = "I64"
    if bad == "shape":
        d["shape"] = [1]
    head = json.dumps({"model.sample": d}).encode()
    token = pack("<Q", 2**32 if bad == "length" else len(head)) + head + b"xzcd"
    digest = sha256(token).hexdigest()
    if bad == "hash":
        digest = "a" * 64
    if bad == "payload":
        token = token[:-1] + b"e"
    if bad == "truncated":
        token = token[:-1]
    if bad == "trailing":
        token += b"."
    path = tmp_path / "trial"
    path.write_bytes(token)
    keys = {"model.sample"} if bad != "index" else {"foreign"}
    if bad:
        with pytest.raises(ValueError):
            weights.shard(path, digest, keys)
    else:
        result = weights.shard(path, digest, keys)
        assert result["model.sample"] == ["BF16", [2], 4, sha256(b"xzcd").hexdigest()]
