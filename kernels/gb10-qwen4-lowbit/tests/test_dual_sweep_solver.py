"""CPU-only checks for the NumPy assignment and independent host reader."""

from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def solver(monkeypatch):
    monkeypatch.syspath_prepend(Path(__file__).resolve().parents[1])
    import dual_sweep

    return dual_sweep


def test_scale_rounding(solver):
    raw = np.array(
        [0x3F008000, 0x3F018000, 0x80000000, 0x3F018001, 0x3F007FFF], dtype="<u4"
    )
    assert solver.rounded(raw.view("<f4")).tolist() == [
        0x3F00,
        0x3F02,
        0x8000,
        0x3F02,
        0x3F00,
    ]


def test_literal(solver):
    from dual_grid import scalar

    rng = np.random.default_rng(770)
    grid = np.sort(rng.normal(0, 0.03, (42, 2, 4)).astype("<f4"), axis=-1)
    g = solver.rounded(grid)
    z = solver.fp(solver.rounded(rng.normal(0, 0.03, (256, 8))))
    codes = np.arange(256, dtype=np.uint8)
    words, *_ = solver.solve(z, g, codes)
    for j, v in enumerate(z):
        vals = (
            solver.rounded(solver.fp(g) * solver.fp([0x3F00 + j]))
            .reshape(42, 8)
            .tolist()
        )
        assert int(words[j]) == scalar(
            v.tolist(), vals, solver.check.kernel.dual.WALSH, [240] * 42
        )
    tied = np.zeros_like(g)
    words, tags, ties, tree = solver.solve(z, tied, codes)
    assert not words.any() and not tags.any() and ties.all() and not tree.any()


def test_host_stream(solver, tmp_path):
    # A 32-weight block is four u32 words in the pre-packing stream.
    k = 512
    idx = np.arange(64, dtype=np.int64) * (4 * k - 1) // 63
    data = np.arange(64 * 4 * k * 4, dtype="<u4").reshape(64, 4 * k, 4)
    path = tmp_path / "01.words"
    path.write_bytes(data.tobytes())
    scales = np.arange(64, dtype=np.uint8)
    (tmp_path / "01.scales").write_bytes(scales.tobytes())
    ref = {
        "candidates": {"dual": {"words": solver.digest(data.tobytes())}},
        "scales": solver.digest(scales.tobytes()),
    }
    out = solver.packet(tmp_path, 1, idx, k, ref, "dual", scales)
    assert np.array_equal(out, data[np.arange(64), idx].ravel())
    with path.open("ab") as f:
        f.write(b"!")
    with pytest.raises(ValueError):
        solver.packet(tmp_path, 1, idx, k, ref, "dual", scales)
