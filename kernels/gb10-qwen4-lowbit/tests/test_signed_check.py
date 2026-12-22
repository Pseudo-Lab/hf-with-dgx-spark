"""Require a real W3 attention crossover, including graph order and width."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import signed_check as check


def history():
    captures = []
    for n in (1, 2, 4, 4, 6, 6, 8, 8):
        q = [f"z_sq_2048_{n}"]
        out = [f"sq_4096_{n}"] if n >= 4 else []
        captures += ((q + out) * 3 + out) * 10
    return captures


def test_launch_order():
    hits = history()
    assert len(hits) == 480
    check.expect(check.calls(["w3_up", *hits, "w3_down"]))
    for bad in (hits[1:], hits + hits, hits[::-1], sorted(hits)):
        with pytest.raises(ValueError):
            check.expect(bad)


def fixture():
    control = {"traces": {"short": {"output": list(range(128))}}}
    cold = []
    for k, widths in check.WIDTHS.items():
        layers = 30 if k == 2048 else 40
        for n in widths:
            cold.append(
                {
                    "k": k,
                    "layers": layers,
                    "width": n,
                    "outputs": n * layers * (12288 if k == 2048 else 2048),
                    "hashes": [f"{i:064x}" for i in range(60 if k == 2048 else 40)],
                    "us": [
                        [arm, 50 * layers if arm == "lane" else 25 * layers]
                        for arm in check.ORDER
                    ],
                }
            )
    samples = [
        {
            "arm": arm,
            "samples": {
                "short": {
                    "ids": list(range(128)),
                    "decode_tok_s": 100 if arm == "lane" else 120,
                    "ttft_ms": 50,
                    "total_ms": 1350,
                }
            },
        }
        for arm in check.REPLIES
    ]
    return {
        "captured": history(),
        "control_calls": [],
        "bytes": 1107558400,
        "traces": dict.fromkeys(check.ARMS, control["traces"]),
        "cold": cold,
        "runs": samples,
    }, control


def test_paired():
    test, source = fixture()
    report = check.table(test, source)
    assert len(report["cold"]) == 26
    assert report["cold"][0]["speedup"] == 2
    assert report["replies"][0]["wins"] == 8
    assert report["replies"][0]["speedup"] == 1.2


@pytest.mark.parametrize(
    "bad", ["calls", "size", "hash", "sample", "width", "replay", "nan", "short"]
)
def test_tamper(bad):
    test, source = fixture()
    if bad == "calls":
        test["control_calls"] = test["captured"]
    elif bad == "size":
        test["bytes"] += 1
    elif bad == "sample":
        test["runs"][2]["samples"]["short"]["ids"][0] = 1
    elif bad == "hash":
        test["cold"][0]["hashes"][0] = "invalid"
    elif bad == "width":
        test["cold"][1]["width"] = 1
    elif bad == "replay":
        test["cold"][1]["us"].pop()
    elif bad == "nan":
        test["cold"][1]["us"][0][1] = float("nan")
    else:
        test["cold"].pop()
    with pytest.raises(ValueError):
        check.table(test, source)
