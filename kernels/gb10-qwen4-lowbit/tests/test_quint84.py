"""Check all five packet remainders in both K directions."""

from importlib import import_module

import pytest
import torch
from test_dual84 import banks
from test_radix84 import levels, samples


def packet_reference(tags, k):
    # Rearrange canonical group tags, independently of the encoder's
    # arithmetic. Four tags for one lane occupy distinct output words.
    width = k // 64
    tiles = (
        tags.reshape(tags.shape[0], -1, 2, 8, width, 2, 4)
        .permute(0, 1, 4, 3, 6, 5, 2)
        .reshape(-1, width, 32, 4)
    )
    head = width - width % 5
    bulk = tiles[:, :head].reshape(-1, 5, 32, 4).transpose(1, 2).reshape(-1, 5, 4)
    tail = tiles[:, head:].reshape(-1, 4)
    rest = torch.nn.functional.pad(tail, (0, 0, 0, -len(tail) % 5)).reshape(-1, 5, 4)
    packets = torch.cat((bulk, rest)).long()
    return (packets * (84 ** torch.arange(5))[:, None]).sum(1).int()


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5])
def test_packet_order(gb10, n, same):
    api = import_module(gb10.__name__ + ".lane_tables")
    dev = torch.device("cuda", torch.cuda.current_device())
    enc = api.Encoder(levels().to(dev), walsh=True, sign128=True)
    ids = torch.arange(8, device=dev).view(1, 8) % n
    grid = banks(dev)
    for m, k in ((1024, 2048), (2048, 512)):
        data, tags = samples(n, m, k)
        raw = data.to(dev)
        codes = torch.arange(n * m // 128, device=dev).byte().view(n, -1)
        old = api.dual_stripes(enc.pack(raw, radix84=True), codes, grid)
        with api.front.observe() as hits:
            new = api.quintets(raw, codes, grid)
        assert hits == ["quint84_pack"]
        scalars = n * m * k // 16
        assert new.low.nbytes == old.low.nbytes
        assert torch.equal(new.low.flatten()[:scalars], old.low[:scalars])
        assert torch.equal(new.low[scalars // 4 :].cpu(), packet_reference(tags, k))
        x = torch.randn((1 if k == 2048 else 8, k), device=dev, dtype=torch.bfloat16)
        with api.single_route_tables():
            same(new.project(x, ids), old.project(x, ids))
        for bad in (-1, 4, 0x08888888):
            raw[-1, -1, -1] = bad
            with pytest.raises(ValueError):
                api.quintets(raw, codes, grid)


def test_quint_policy(monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(Path(__file__).resolve().parents[1] / "torch-ext")
    from gb10_qwen4_lowbit import lane_tables as api

    initial = api._QUINT.get()
    for bad in (True, None, 4, (True, 8), (1, 8), (4, 16), (4,), (4, 8, 4), [4, 8]):
        with pytest.raises(ValueError), api.quint_warps(panel=bad):
            pass
        assert api._QUINT.get() == initial
    with pytest.raises(RuntimeError), api.quint_warps(token=(4, 8), panel=(8, 4)):
        assert api._QUINT.get() == ((4, 8), (8, 4))
        with api.quint_warps():
            assert api._QUINT.get() == initial
        assert api._QUINT.get() == ((4, 8), (8, 4))
        raise RuntimeError("capture cancelled")
    assert api._QUINT.get() == initial


def test_independent_digits(monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(Path(__file__).resolve().parents[1] / "torch-ext")
    from gb10_qwen4_lowbit import lane_tables as api

    for bad in (True, None, 4, ["mul"], "reset", "warp", "Mul"):
        with pytest.raises(ValueError), api.quint_digits(bad):
            pass
    assert api._DIGITS.get() == "token"
    with pytest.raises(RuntimeError), api.quint_digits():
        assert api._DIGITS.get() == "mul"
        with (
            api.quint_digits("token"),
            api.warp_signs(),
            pytest.raises(ValueError),
            api.quint_digits("digits"),
        ):
            pass
        with pytest.raises(ValueError), api.warp_signs():
            pass
        assert not api._WARP_SIGNS.get() and api._DIGITS.get() == "mul"
        raise RuntimeError("capture failed")
    assert api._DIGITS.get() == "token" and not api._WARP_SIGNS.get()


def test_tail_reciprocal():
    limit = 1 << 32
    c = (limit + 83) // 84
    bound = (limit - 1) // 84
    # The maximum overestimate for v/84 in the reduced domain
    # is strictly less than that of the next integer step.
    assert c == 51_130_564
    assert 0 < (84 * c - limit) * bound < limit
    assert 84**5 < limit
    for x in [0, limit - 1, *[84**i + d for i in range(1, 6) for d in (-1, 0, 1)]]:
        packet = x
        for i in range(5):
            q = packet // 84 if not i else packet * c >> 32
            assert packet - 84 * q == x // 84**i % 84
            packet = q
    # Multiplication alone would be wrong at full width.
    boundary = bound * 84 - 1
    assert (boundary * c >> 32) != boundary // 84
