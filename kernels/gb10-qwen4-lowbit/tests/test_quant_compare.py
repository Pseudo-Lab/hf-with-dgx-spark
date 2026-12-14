import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import quant_compare as qc


def blocks(changes):
    return [
        {"block": i, "targets": i + 1, "nll_sum": (i + 1) * c}
        for i, c in enumerate(changes)
    ]


def test_paired_block_resampling():
    same = blocks([1] * 16)
    twice = blocks([1 + math.log(2)] * 16)
    res = qc.loss_change(same, same, repeats=80)
    assert res["ppl_relative_change"] == 0
    assert res["block_resample_quantiles"] == [0, 0, 0]
    plus = qc.loss_change(same, twice, repeats=80)
    assert plus["ppl_relative_change"] == pytest.approx(1.0)
    assert plus["block_resample_quantiles"] == pytest.approx([1.0] * 3)
    assert plus["higher_nll_blocks"] == 16
    assert qc.loss_change(twice, same, repeats=80)[
        "ppl_relative_change"
    ] == pytest.approx(-0.5)


def test_irregular_last_block_is_weighted():
    a = blocks([2] * 10)
    b = blocks([2] * 9 + [3])
    res = qc.loss_change(a, b, repeats=88)
    assert res["ppl_relative_change"] == pytest.approx(math.expm1(10 / 55))
    assert res == qc.loss_change(a, b, repeats=88)
    a[-1]["targets"] = 3
    with pytest.raises(ValueError, match="alignment"):
        qc.loss_change(a, b, repeats=2)


def test_changed_grid_guard():
    a = {
        "quality": {"kmmlu": [], "checks": []},
        "profile": "channel-4",
        "options": {"bits": [[3, 4]]},
    }
    b = dict(a)
    b.update(profile="coupled-4", options={"bits": [[4, 4]], "coupled": True})
    with pytest.raises(ValueError, match="grid"):
        qc.compare(a, b, [], [])
