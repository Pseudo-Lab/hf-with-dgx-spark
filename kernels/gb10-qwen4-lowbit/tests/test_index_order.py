"""Exercise the shape and numerical checks without a GPU."""

import pytest

import index_order_check as audit


def test_cancellation_orders():
    rows = audit.trees()
    assert len(rows) == 16
    assert [r["capacity"] for r in rows if r["fixed"] != r["prior"]] == [32768]
    assert (
        audit.halves()
        == "5ac5be98aedc54874efd99f0cd71703d5bf02d398222586a561effc6818abb42"
    )
    assert sum(x["lengths"] for x in audit.lengths()) == 7680
    assert sum(x["fp32"] for x in audit.lengths()) == 4 * sum(range(513, 8193))


def test_changed_topk():
    row = {
        "native": "0" * 64,
        "prior": {
            "dot": [0.0] * 4,
            "values": [0.0] * 4,
            "mask_errors": 32,
            "bf16_errors": 16384,
            "digest": "1" * 64,
        },
        "fixed": {
            "dot": [2.0**-25] * 4,
            "values": [2.0**-9] * 4,
            "mask_errors": 0,
            "bf16_errors": 0,
            "digest": "0" * 64,
        },
    }
    audit.example(row)
    for key in row["fixed"]:
        with pytest.raises(ValueError):
            audit.example({**row, "fixed": {**row["fixed"], key: row["prior"][key]}})


def test_random_scores():
    cases = [
        {
            "width": w,
            "rows": [
                {
                    "d": d,
                    "reference": "0" * 64,
                    "actual": "0" * 64,
                    "old": int(w == 8192 and d >= 4),
                    "new": 0,
                    "fp32": 4 * d * w,
                }
                for d in audit.WIDTHS
            ],
        }
        for w in audit.GROUPS
    ]
    audit.compare(cases)
    for key, val in (("actual", "1" * 64), ("new", 1), ("fp32", 0), ("old", 0)):
        r = cases[-1]["rows"][-1]
        previous = r[key]
        r[key] = val
        with pytest.raises(ValueError):
            audit.compare(cases)
        r[key] = previous
