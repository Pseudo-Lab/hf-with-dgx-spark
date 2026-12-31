"""CPU reference spectra, byte limits, and corruption guards."""

import math

import numpy as np
import pytest

import spectral_check as check
import spectral_plan as plan


def test_independent_svd():
    rng = np.random.default_rng(77)
    a = rng.normal(0, 0.02, (256, 256)).astype("<f4").view("<u4")
    raw = (a >> 16).astype(np.uint16)
    matrix = np.tile(raw, (2, 8))
    x = (a & 0xFFFF0000).view("<f4").astype(np.float64)
    # Direct SVD of the one repeated tile, not eigensolving the Gram matrix.
    s = np.linalg.svd(x, compute_uv=False)
    spectrum = sorted(np.tile(s * s, 16))
    expected = [round(float(x.var()) * plan.VAR_SCALE)]
    for k in [204, 409, 819]:
        estimate = 1 + k / math.fsum(
            math.log(v / spectrum[-k - 1]) for v in spectrum[-k:]
        )
        expected.append(round(estimate * plan.ALPHA_SCALE))
    assert plan.measure(matrix) == expected
    assert plan.measure(matrix.T) == expected


def test_invalid_spectrum():
    for values in (
        np.zeros(4096),
        np.ones(4096),
        np.arange(4095),
        np.full(4096, np.nan),
    ):
        with pytest.raises(ValueError):
            plan.hill(values)
    with pytest.raises(ValueError):
        plan.measure(np.ones((256, 256), dtype=np.uint16))


def stats():
    def group(i):
        return [10**7] + [plan.ALPHA_SCALE * (2 + i)] * 3

    return [[[group(0), group(1), group(2)]] * 256 for _ in range(40)]


def test_score_and_budgets():
    d = stats()
    rows, gamma = plan.scores(d, 1)
    # Equal counts of alpha 2, 3, 4. Population variance is 2/3.
    assert gamma == 6
    assert rows[0][0] == 4 * rows[0][3]
    assert rows[0][0] - rows[0][1] == 3 * 256 * 10**7
    assert rows[0][0] - rows[0][2] > 64 * (rows[0][0] - rows[0][1])
    schedules = plan.schedule(d)
    assert set(schedules) == {"variance", "tail5", "tail10", "tail20"}
    for result in schedules.values():
        mask = result["mask"]
        assert (
            result["resident_bytes"]
            == plan.budget.footprint(mask)["resident_bytes"]
            <= plan.LIMIT
        )
        assert check.changed(mask, mask) == 0
    assert schedules["tail10"]["mask"] == schedules["tail5"]["mask"]


@pytest.mark.parametrize(
    "fault",
    [
        lambda d: d.pop(),
        lambda d: d[1].pop(),
        lambda d: d[2][1].pop(),
        lambda d: d[3][0][0].__setitem__(1, plan.ALPHA_SCALE),
        lambda d: d[4][0][0].__setitem__(0, False),
    ],
)
def test_bad_data(fault):
    x = stats()
    fault(x)
    with pytest.raises(ValueError):
        plan.validate(x)
