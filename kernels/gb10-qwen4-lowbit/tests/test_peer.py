import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import evidence as ev
import peer_check as c
import peer_text as text


@pytest.mark.parametrize(
    "s,expected",
    [
        ("<think>625 or 100?</think>Final answer: $625.00.", True),
        ("<think>625</think>$100", False),
        ("<think>625", False),
        ("-625", False),
        ("-$625", False),
        ("625.01", False),
        ("625,000", False),
        ("625.00.", True),
        ("625.0\n", True),
        ("625 / 3", False),
    ],
)
def test_single_example(s, expected):
    assert c.amount(s, True) is expected
    assert not c.amount(s, False)


def test_pin(tmp_path):
    (tmp_path / text.BENCH).write_text("raise AssertionError('untrusted file')")
    with pytest.raises(ValueError, match="source"):
        text.terms(tmp_path)


def test_control():
    assert c.control("lossless-plus", "screen-dfauto") == "reference"
    assert c.control("channel-3", "mtp2") == "channel-3-plain"
    with pytest.raises(ValueError, match="screening"):
        c.key("channel-4", "screen-plain")


def test_endpoints(monkeypatch):
    output = [7, 8, 248046]
    seq = {
        "output_tokens": 3,
        "output_sha256": c.public_suite.ids_sha(output),
        "stop": "stop",
        "amount": True,
    }
    tok = SimpleNamespace(decode=lambda *a, **k: "625")
    assert c.grade(seq, output, tok, "GSM8K")
    assert c.grade(seq, output, tok, "CODE") is None
    with pytest.raises(ValueError, match="Stop"):
        c.grade(dict(seq, stop="length"), output, tok, "CODE")
    with pytest.raises(ValueError, match="Changed"):
        c.grade(seq, [9, 8, 248046], tok, "CODE")
    monkeypatch.setattr(c.trace_check, "environment", lambda *_: None)
    spec = [{"name": "0-GSM8K", "task": "GSM8K", "max_tokens": 512}]
    monkeypatch.setattr(c, "INPUT", ev.fingerprint(spec))
    monkeypatch.setattr(c, "PUBLISHED", ev.fingerprint([]))
    control = {"profile": "reference", "traces": {}}
    row = dict(
        seq,
        name="0-GSM8K",
        repeat=0,
        capacity=2048,
        first_ns=7,
        decode_ns=23,
        total_ns=31,
        matched=[0],
        single_steps=2,
    )
    d = {
        "key": "reference",
        "profile": "reference",
        "method": "reference",
        "traces_sha256": ev.fingerprint({}),
        "prompts": spec,
        "published": [],
        "draft": None,
        "measured_at": "0" * 40,
        "sources": dict.fromkeys(c.SOURCES, "1" * 64),
        "baseline": None,
        "runs": [[row]],
    }
    d["verified"] = ev.fingerprint(d)
    c.audit(d, d, control, git=False)
    s = c.summary(d)["0-GSM8K"]
    assert s["tokens_per_step"] == 1 and s["decode_tps"] == pytest.approx(2e9 / 23)
    for edit, message in [
        ({"first_ns": 9}, "Clock"),
        ({"single_steps": 1}, "emitted"),
        ({"capacity": 4096}, "trial"),
        ({"stop": "length"}, "length"),
    ]:
        a = deepcopy(d)
        a["runs"][0][0].update(edit)
        a["verified"] = c.grid.fingerprint(a)
        with pytest.raises(ValueError, match=message):
            c.audit(a, a, control, git=False)
