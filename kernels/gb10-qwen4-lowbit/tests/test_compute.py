"""Regression cases for BF16 operation order, packing and cache format."""

from types import SimpleNamespace

import pytest
import torch


def random(*shape):
    return torch.randn(*shape, device="cuda", dtype=torch.bfloat16)


@pytest.mark.parametrize(
    "bits,group,compact",
    [
        (2, 32, True),
        (2, 128, True),
        (3, 64, True),
        (3, 128, False),
        (4, 64, True),
        (4, 64, False),
        (12, 128, False),
        (16, 64, False),
    ],
)
def test_preflight(gb10, bits, group, compact):
    # Includes all batched_mm cutovers, the singleton and both sides of
    # grouped_mm's three different FP32 fold orders.
    dev = torch.device("cuda", torch.cuda.current_device())
    gb10.checks.qualify(dev, bits, group, compact)
    assert (dev, bits, group, compact) in gb10.checks.QUALIFIED


def test_high_plane_regression(gb10, same):
    # The original one-byte W3 plane could reconstruct the right weights
    # while changing K order in the following dot. Check the product itself.
    torch.manual_seed(919)
    labels = torch.arange(7, -1, -1, device="cuda")
    for _, m, k in gb10.checks.PROJECTIONS:
        w = gb10.pack(random(8, m, k), 3, group=64, steps=4, starts=3)
        x = random(1 if k == 2048 else 8, k)
        rhs = x.expand(8, k)
        same(
            gb10.kernels.project(x, w, labels),
            torch.bmm(w.reference()[labels], rhs[:, :, None]).squeeze(-1),
        )


@pytest.mark.parametrize("bits", [2, 3, 4, 12])
def test_repeated_routes(gb10, same, bits):
    ids = torch.randint(0, 5, (12, 8), device="cuda")
    for _, m, k in gb10.checks.PROJECTIONS:
        shape = (5, m, k)
        raw = random(*shape)
        w = (
            gb10.lossless.encode(raw)
            if bits == 12
            else gb10.pack(raw, bits, compact=True)
        )
        x = random(12 if k == 2048 else ids.numel(), k)
        rhs = x.repeat_interleave(8, 0) if k == 2048 else x
        ref = torch.bmm(w.reference()[ids.flatten()], rhs[:, :, None]).squeeze(-1)
        same(gb10.kernels.project(x, w, ids, ids.flatten().sort()), ref)


def test_jobs(gb10):
    for count in (1, 2, 16, 17, 32, 33, 63, 64, 65, 80, 81, 127, 128, 255, 8192):
        labels = torch.arange(8, device="cuda") * 29
        ids = labels.repeat(count, 1)
        idx, (offsets, _, sizes, _, _) = gb10.kernels.schedule(ids)
        assert sizes[6:] == [count * 8, count]
        assert torch.equal(
            offsets[labels], torch.arange(1, 9, device=ids.device) * count
        )
        assert torch.equal(ids.flatten()[idx], ids.flatten().sort().values)
    for ids in [
        torch.tensor([-1, 3]),
        torch.tensor([256]),
        torch.empty(0, dtype=torch.long),
        torch.zeros(8193, dtype=torch.long),
        torch.zeros(8193, 8, dtype=torch.long),
    ]:
        with pytest.raises(ValueError):
            gb10.kernels.schedule(ids.cuda())


def test_restore_every_bf16_value(gb10, same):
    x = torch.arange(65536, device="cuda").short().view(torch.bfloat16)
    # Exercise both narrow and literal blocks, including signed zeros, all
    # payload bits of NaNs, and the other finite and nonfinite encodings.
    for w in (x.view(2, 128, 256), x.view(256, 256).T.contiguous().view(2, 128, 256)):
        p = gb10.lossless.encode(w)
        same(p.reference(), w)
        same(gb10.kernels.unpack(p), w)
        table = gb10.lossless.VerbatimEmbedding(512, w.device)
        table.fill(torch.chunk(w, 2))
        ids = torch.arange(512, device=w.device).flip(0)
        same(table(ids), w.view(-1, 128)[ids])
        assert (
            table.nbytes
            == w.numel() * 12 // 8 + w.numel() // 128 * 4 + table.literals.numel()
        )


@pytest.mark.parametrize("m,k", [(8192, 2048), (4096, 2048), (2048, 4096)])
@pytest.mark.parametrize("exact", [True, False])
def test_linear(gb10, same, m, k, exact):
    raw = random(m, k)
    tb = raw.view(gb10.dense.tiled(m, k))
    p = gb10.lossless.encode(tb) if exact else gb10.pack(tb, 4, group=32)
    layer = gb10.PackedLinear(p)
    w = raw if exact else p.reference().view(m, k)
    for batch, tokens in [(1, 1), (1, 2), (3, 5)]:
        x = random(batch, tokens, k)
        same(layer(x), torch.nn.functional.linear(x, w))
    with pytest.raises(RuntimeError):
        layer(x.float())
    p.low = p.low.clone()
    with pytest.raises(RuntimeError):
        layer(x)


@pytest.mark.parametrize("shape", [(248320, 2048)])
@pytest.mark.parametrize("exact", [True, False])
def test_vocab_preflight(gb10, shape, exact):
    gb10.dense.qualify_dense(
        torch.device("cuda", torch.cuda.current_device()), *shape, exact
    )


def test_guards(kernel):
    for arg in [
        0,
        12,
        16,
        True,
        [],
        [(2, 3)] * 39,
        [(2,)] * 40,
        [(3, 4.0)] * 40,
        [(3, 5)] * 40,
    ]:
        with pytest.raises(ValueError):
            kernel.model.layout(arg)
    for bits in (2, 3, 4):
        assert kernel.model.layout(bits) == [(bits, bits)] * 40
    with pytest.raises(ValueError):
        kernel.model._blocks(SimpleNamespace(training=True))
    with pytest.raises(ValueError):
        kernel.dense.tiled(16, 2048)


def test_cache_refuses_overwrite(kernel, tmp_path):
    p = tmp_path / "weights.safetensors"
    p.write_bytes(b"keep")
    for name in [p, p.with_suffix(".bin")]:
        with pytest.raises(ValueError):
            kernel.save_cache(None, name)
    assert p.read_bytes() == b"keep"
