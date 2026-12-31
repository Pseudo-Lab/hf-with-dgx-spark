"""Validate balanced prefill timings and independent proof digests."""

from copy import deepcopy

import pytest

import packed_prefill_check as c


def test_balanced():
    rows = [
        {
            "mode": mode,
            "digest": "verified",
            "ttft_ms": 12 if mode == "A" else 6,
            "decode_tok_s": 100,
            "total_ms": 162 if mode == "A" else 156,
        }
        for mode in c.ORDER
    ]
    res = c.paired(rows, "verified")
    assert res["ttft_ms"] == {
        "prior": 12,
        "native": 6,
        "faster_pairs": 4,
        "ratio": 2,
        "min_pair": 2,
        "max_pair": 2,
    }
    assert res["total_ms"]["ratio"] == pytest.approx(162 / 156)
    for k, v in (
        ("mode", "A"),
        ("total_ms", 155),
        ("ttft_ms", float("nan")),
        ("decode_tok_s", 0),
        ("digest", "other"),
    ):
        changed = deepcopy(rows)
        changed[1][k] = v
        with pytest.raises(ValueError):
            c.paired(changed, "verified")
    with pytest.raises(ValueError):
        c.paired(rows[:-1], "verified")


def test_paths_match_binary(kernel):
    import check_ptx

    names = set.union(*c.OPS.values())
    assert set(kernel.front._GROUP_WARPS) == names
    assert all(check_ptx.EXPECTED["gb10-qwen4-lowbit"][name] == 9 for name in names)
    assert c.WIKI["wiki8065"][1] + c.PROOF - 1 == 8192
