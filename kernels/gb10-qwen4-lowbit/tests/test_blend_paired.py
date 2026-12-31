"""Paired question and block invariants for the four-bit layout comparisons."""

from itertools import combinations

import pytest

import blend_paired as bp


@pytest.mark.parametrize("n", [2, 3])
def test_coverage(n):
    layouts = bp.LAYOUTS[:n]
    pairs = bp.comparisons(layouts)
    assert len(pairs) == 1 + 3 * n + n * (n - 1) // 2
    assert pairs[0] == ("reference", "attn-proj")
    assert set(pairs[1:]) == {(a, b) for b in layouts for a in bp.BASES} | set(
        combinations(layouts, 2)
    )


def test_no_posthoc_order():
    with pytest.raises(ValueError, match="layouts"):
        bp.comparisons(("blend4", "spread4"))


def test_restricted_rank_and_free_answer():
    row = {
        "subject": "law",
        "row": 2,
        "ids_sha256": "x",
        "correct": False,
        "letter": "C",
        "choice": False,
        "option_logits": [3.5, 3.5, 1, 0],
    }
    logits, actual = bp.restricted([row])
    assert logits[0]["choice"] == "A" and actual[0]["letter"] == "C"
    second = dict(row, option_logits=[3.5, 4, 1, 0])
    bucket, safe, flipped = bp.margins.decision(
        logits[0], bp.restricted([second])[0][0]
    )
    assert bucket == 0 and not safe and flipped


def test_paired_blocks():
    blocks = [{"block": i, "nll_sum": 2.0, "targets": 2} for i in range(9)]

    def record(b):
        return {"ids_sha256": "a", "blocks": b}

    x = record(blocks)
    observed = bp.corpus(x, x)
    assert observed["ppl_relative_change"] == 0
    assert observed["block_resample_quantiles"] == [0, 0, 0]
    with pytest.raises(ValueError, match="corpus"):
        bp.corpus(x, dict(x, ids_sha256="changed"))
    with pytest.raises(ValueError, match="alignment"):
        bp.corpus(x, record(blocks[::-1]))
