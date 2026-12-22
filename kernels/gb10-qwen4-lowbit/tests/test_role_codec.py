"""Physical payload, plane and basis tests. No CUDA or model files needed."""

from itertools import product

import numpy as np
import pytest

import role_axis as codec


@pytest.mark.parametrize("binary", [False, True])
@pytest.mark.parametrize("width", [1, 5, 8, 13, 512, 2048])
def test_storage(width, binary):
    x = np.random.default_rng(width).normal(size=(9, width)).astype(np.float32)
    x[0] = 0
    raw, y = codec.encode(x, binary=binary)
    assert len(raw) == 9 * (2 + ((width + 7) // 8 if binary else (width + 4) // 5))
    assert np.isfinite(y).all() and (y[0] == 0).all()
    assert np.square(x - y).sum() <= np.square(x).sum()
    with pytest.raises(ValueError):
        codec.unpack(raw[:-1], x.shape, binary=binary)


def test_ternary():
    # Brute-force all small supports including ties and empty input energy.
    x = np.asarray(list(product((-2, -1, 0, 1, 2), repeat=4)), dtype=np.float32)
    signs = np.asarray(list(product((-1, 0, 1), repeat=4)), dtype=np.float32)
    digit, scale = codec.fit(x)
    q = digit.astype(np.float64) - 1
    for a, b, v in zip(x.astype(np.float64), q, scale, strict=True):
        den = np.maximum(np.square(signs).sum(axis=1), 1)
        best = np.square(signs @ a) / den
        got = np.square(a @ b) / max(b @ b, 1)
        assert best.max() == got
        assert v[0] == np.float16((a @ b) / max(b @ b, 1))


def test_invalid():
    for v in (243, 255, 3):
        with pytest.raises(ValueError):
            codec.unpack(bytes([0, 0, v]), (1, 1))
    with pytest.raises(ValueError):
        codec.fit(np.array([[np.nan]], np.float32))
    with pytest.raises(ValueError):
        codec.hadamard(np.ones((3, 5), np.float32))


def test_roles():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(16, 2048)).astype(np.float32)
    sign = rng.choice([-1, 1], size=(1, 2048)).astype(np.float32)
    u = codec.basis(x, "gate_up", sign)
    assert np.array_equal(u.T, codec.basis(x.T, "down", sign))
    assert np.allclose(x, codec.basis(u, "gate_up", sign, inverse=True), atol=1e-6)
    assert np.allclose(x.T, codec.basis(u.T, "down", sign, inverse=True), atol=1e-6)
