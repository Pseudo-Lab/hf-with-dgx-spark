"""Small CPU fixtures for the edit experiment and packed suffix dispatch."""

import pytest

import qsa_tail_check as c


@pytest.mark.parametrize(
    ("span", "name", "width"),
    [
        (128, "attend_short_tail", 16),
        (256, "attend_short_tail", 16),
        (384, "attend_sparse_tail", 32),
        (30592, "attend_sparse_tail", 32),
    ],
)
def test_dispatch(span, name, width):
    assert c.variant(span) == (name, width)


def test_order():
    assert c.ORDER == "TABBAT"
    assert c.cases(0) == ("anchor", "tail1", "tail16", "shorter")
    assert c.cases(5) == ("anchor", "shorter", "tail16", "tail1")
    assert c.spans(8192) == (128, 512, 2048, 8064)


def test_observed_qsa():
    q = [{"rows": s, "tokens": 8185} for s in (0, 8185, 8064, 7936, 7808)]
    row = {
        "scans": 30,
        "qsa": q,
        "delta": [],
        "calls": {
            "scan": {"delta_scan": 30},
            "fusion": {"fused_delta_prepare": 30},
            "join": {"residual_norm": 79, "consumed": 79},
            "qsa": {"attend_sparse": 1},
        },
    }
    c.calls("A", row)
    row["calls"]["qsa"].update(attend_short_tail=2, attend_sparse_tail=1)
    c.calls("B", row)
    row["calls"]["qsa"]["attend_short_tail"] = 3
    with pytest.raises(ValueError, match="Different full"):
        c.calls("B", row)
