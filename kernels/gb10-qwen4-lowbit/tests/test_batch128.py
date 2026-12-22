"""The wider run must account for distinct prompts, queued calls and useful IDs."""

import sys
from copy import deepcopy
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import batch128_check as check


def test_fresh_half_and_reversal():
    ids = check.selected()
    assert len(set(ids)) == 128
    assert ids[:64] == check.many.selected()
    assert not set(ids[:64]).intersection(ids[64:])
    assert min(ids) == 0 and max(ids) < 450
    assert len({(j - 250) // 2 for j in ids if j >= 250}) == 64
    assert sum(j < 250 for j in ids) == 64
    assert [len(check.groups(i)) for i in range(4)] == [2, 1, 1, 2]
    for step in range(4):
        flat = [i for group in check.groups(step) for i in group]
        assert flat == list(range(128))[:: 1 if step < 2 else -1]
    for invalid in (-1, 4, True, 1.0):
        with pytest.raises(ValueError):
            check.groups(invalid)


def fake(step):
    fixed = [{"output_sha256": str(i), "prompt": 99} for i in range(128)]
    parts = check.groups(step)
    order = [i for group in parts for i in group]
    calls = [
        {
            "requests": g,
            "count": 64,
            "output_sha256": list(map(str, g)),
            "ttft_ms": 20.0,
            "total_ms": 99.0,
            "decode_ms": 78.0,
        }
        for g in parts
    ]
    row = {
        "step": step,
        "width": len(parts[0]),
        "combined": True,
        "prefill": 8,
        "screened": 8064,
        "groups": [[8] * (len(g) // 8) for g in parts],
        "plans": 640,
        "routed": 640,
        "full": check.ev.fingerprint([fixed[i] for i in order]),
        "peak_bytes": 200,
        "reserved_bytes": 250,
        "setup_s": 1.0,
        "timed": calls,
    }
    return row, fixed


@pytest.mark.parametrize("step", range(4))
def test_arrival_and_counts(step):
    row, fixed = fake(step)
    check.check_row(row, fixed, step, 100)
    rates = check.rates([row], row["width"])
    # At width 64 the first batch blocks the second batch for 99 ms.
    delay = 49.5 if row["width"] == 64 else 0.0
    assert rates["submitted_first_ms"] == 20 + delay
    assert rates["submitted_last_ms"] == 99 + delay
    assert rates["wall_tok_s"] == 1000 * 8192 / (99 * len(row["timed"]))
    assert rates["slot_tok_s"] == 1000 * 63 / 78
    for k, bad in [
        ("combined", 1),
        ("width", 32),
        ("step", step + 1),
        ("plans", 639),
        ("screened", 8063),
        ("groups", []),
        ("full", "x"),
        ("reserved_bytes", 199),
    ]:
        with pytest.raises(ValueError):
            check.check_row({**row, k: bad}, fixed, step, 100)
    for key in ["requests", "output_sha256"]:
        broken = deepcopy(row)
        broken["timed"][0][key].reverse()
        with pytest.raises(ValueError):
            check.check_row(broken, fixed, step, 100)


def test_timeline_includes_prior_call():
    from xml.etree import ElementTree

    import batch128_chart as chart

    record = {"runs": [fake(step)[0] for step in range(4)]}
    bars = chart.timeline(record)
    assert len(bars) == 6
    for i in (1, 5):
        assert bars[i][2:] == pytest.approx((0.099, 0.119, 0.198))
    for i in (0, 2, 3, 4):
        assert bars[i][2:] == pytest.approx((0, 0.020, 0.099))
    svg = ElementTree.fromstring(chart.draw(bars))
    assert svg.tag == "{http://www.w3.org/2000/svg}svg"
    for extra in (-1, 1):
        broken = deepcopy(record)
        broken["runs"] = broken["runs"][:3] if extra < 0 else broken["runs"] * 2
        with pytest.raises(ValueError):
            chart.timeline(broken)
    record["runs"][2]["timed"][0]["requests"].reverse()
    with pytest.raises(ValueError):
        chart.timeline(record)


def test_project_setup_only_once():
    import batch128_chart as chart

    record = {"runs": [fake(step)[0] for step in range(4)]}
    for r in record["runs"]:
        for call in r["timed"]:
            call["total_ms"] = 1000
    assert chart.budget(record) == ({64: (1, 2), 128: (1, 1)}, 1)
    for i in (1, 2):
        record["runs"][i]["setup_s"] = 7
    assert chart.budget(record)[1] == 7
    assert "6,768,13.000000,13.000000" in chart.project(record)
    for i in (1, 2):
        record["runs"][i]["timed"][0]["total_ms"] = 2080
    assert chart.budget(record)[1] is None
