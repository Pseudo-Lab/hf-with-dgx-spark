"""Partial H16 conversion must preserve payload, order and accounting."""

from copy import deepcopy

import pytest
import torch

import h16_shards_check as check


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16])
def test_pad_and_discard(kernel, n):
    mod = kernel.canonical
    x = torch.arange(n * 2).view(n, 2)
    pad = mod._pad(x)
    assert len(pad) == ((n + 7) // 8) * 8
    assert torch.equal(x, pad[:n])
    assert (pad[n:] == x[-1]).all()
    if n % 8 == 0:
        assert pad is x
    raw = kernel.trellis.Expert((len(pad), 16, 512), 3, 128, "cpu", cyclic=True)
    enc = mod.parity.Coded.empty(raw, "h16")
    for key, t in enc.named_buffers():
        if key not in ("base.bias", "tag"):
            t.copy_(
                torch.arange(len(pad))
                .view(len(pad), *([1] * (t.ndim - 1)))
                .expand_as(t)
            )
    got = mod._trim(enc, n)
    assert got.shape == (n, 16, 512) and (got is enc) == (n == len(pad))
    original = dict(enc.named_buffers())
    for key, t in got.named_buffers():
        y = original[key]
        assert torch.equal(t, y if key in ("base.bias", "tag") else y[:n])
        assert t.untyped_storage().nbytes() == t.nbytes
        if n != len(pad) and t.numel():
            assert y.data_ptr() != t.data_ptr()
    for size in (True, 0, len(pad) + 1):
        with pytest.raises(ValueError):
            mod._trim(enc, size)


@pytest.mark.parametrize(
    "shape", [(2,), (0, 1024, 2048), (1, 1, 1), (257, 1, 1), (1, 2048, 512)]
)
def test_reject_cpu_or_incorrect_input(kernel, shape):
    a = torch.empty(shape, dtype=torch.bfloat16)
    with pytest.raises(ValueError):
        kernel.pack_h16(a, None)
    with pytest.raises(ValueError):
        kernel.h16_priors(a, None)


def test_shard_report_integrity():
    sha = "a" * 64
    other = "b" * 64
    m, k = 1024, 2048
    original = {
        "input_sha256": sha,
        "prior": sha,
        "stable_sha256": [sha] * 3,
        "methods": {
            "h16": {"code": sha, "decoded": sha, "bytes": 1024000},
            "base": {"decoded": sha},
        },
    }
    hist = {key: [sha, sha, 0] for key in check.limits(m, k)}
    hist["tag"] = [check.EMPTY, check.EMPTY, 0]
    hist["base.column"] = [sha, other, 1]
    hist["decoded"] = [sha, other, 128]
    row = {
        "layer": 0,
        "expert": 19,
        "part": "gate_up",
        "prior": [sha, sha, 0],
        "input_sha256": sha,
        "old_vs_cache": hist,
        "shard": {key: a[1] for key, a in hist.items() if key != "base"},
        "bytes": 1024000,
        "max_half_steps": 1,
        "column_substitution": dict.fromkeys(hist, 0),
    }
    assert check.checked(row, original, m, k)["effect"] == "column"
    for path, value in [
        (("old_vs_cache", "decoded"), [sha, other, 0]),
        (("old_vs_cache", "code"), [sha, sha, 1]),
        (("old_vs_cache", "tag"), [sha, sha, 0]),
        (("shard", "decoded"), sha),
        (("shard", "base.column"), sha),
        (("shard", "code"), other),
        (("shard", "base.scale"), other),
        (("column_substitution", "base.column"), 1),
        (("column_substitution", "base.low"), -1),
    ]:
        bad = deepcopy(row)
        a, b = path
        bad[a][b] = value
        with pytest.raises(ValueError):
            check.checked(bad, original, m, k)


def test_real_shapes_and_reordered_shards(gb10):
    dev = torch.device("cuda", torch.cuda.current_device())
    g = torch.Generator(device=dev).manual_seed(2907)
    gain = torch.randn(8192, device=dev, dtype=torch.bfloat16, generator=g) * 0.1
    x = (
        torch.randn(9, 1024, 2048, device=dev, dtype=torch.bfloat16, generator=g)
        * 0.015
    )
    y = torch.randn(9, 2048, 512, device=dev, dtype=torch.bfloat16, generator=g) * 0.011
    p, q = gb10.h16_priors(x, gain)
    chosen = [8, 4, 2]
    pr, qr = gb10.h16_priors(x[chosen], gain)
    for a, b in ((p, pr), (q, qr)):
        assert torch.equal(a[chosen].view(torch.int32), b.view(torch.int32))
    for raw, prior, subset in ((x, p, pr), (y, q, qr)):
        large = gb10.pack_h16(raw, prior)
        part = gb10.pack_h16(raw[chosen], subset)
        target = dict(large.named_buffers())
        for key, value in part.named_buffers():
            base = target[key]
            compare = base if key in ("base.bias", "tag") else base[chosen]
            assert torch.equal(value.view(torch.uint8), compare.view(torch.uint8))
        assert torch.equal(
            large.reference()[chosen].view(torch.int16),
            part.restore().view(torch.int16),
        )
    for bad in (None, p[:1], p.half(), p.neg().T, torch.full_like(p, float("nan"))):
        with pytest.raises(ValueError):
            gb10.pack_h16(x, bad)
    with pytest.raises(ValueError):
        gb10.h16_priors(y, gain)
    with pytest.raises(ValueError):
        gb10.h16_priors(x, gain.float())
