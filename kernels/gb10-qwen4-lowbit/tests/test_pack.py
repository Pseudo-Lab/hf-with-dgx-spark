import pytest
import torch

BITS = (2, 3, 4)


@pytest.mark.parametrize("bits", BITS)
def test_wire_order(kernel, bits):
    # Hand-pack ascending then descending codes into signed words.
    p = kernel.packing.Packed((1, 16, 128), bits, 64, "cpu")
    codes = [(i if i < 16 else 31 - i) % (1 << bits) for i in range(32)] * 4
    width = 4 if bits == 4 else 2

    def signed(n, w):
        return (n + (1 << (w - 1))) % (1 << w) - (1 << (w - 1))

    def words(step, mask, shift):
        return [
            signed(
                sum(
                    ((codes[start + j] >> shift) & mask)
                    << (j * (width if step == 8 else 1))
                    for j in range(step)
                ),
                step * (width if step == 8 else 1),
            )
            for start in range(0, 128, step)
        ]

    p.low[:] = torch.tensor(words(8, (1 << width) - 1, 0))
    if bits == 3:
        p.high[:] = torch.tensor(words(16, 1, 2))
    p.scale.fill_(0.5)
    p.bias.fill_(-1)
    p.column.fill_(2)
    assert p.reference()[0, 0].tolist() == [i - 2 for i in codes]
    assert p.reference(1, 1).shape == (0, 16, 128)


@pytest.mark.parametrize("bits", BITS)
@pytest.mark.parametrize("g", (32, 64, 128))
@pytest.mark.parametrize("compact", (False, True))
def test_roundtrip(gb10, same, bits, g, compact):
    w = torch.randn(7, 32, 256, dtype=torch.bfloat16, device="cuda") * 0.035
    w[0].zero_()
    w[1].fill_(0.25)
    w[2, :, ::15] = 0
    p = gb10.pack(w, bits, group=g, compact=compact)
    stored = (
        w.numel() * bits
        + w.numel() // g * (16 if compact else 32)
        + 7 * 256 * 16
        + 7 * 32 * 32 * int(compact)
    )
    assert p.nbytes * 8 == stored
    y = p.reference()
    assert torch.isfinite(y).all()
    assert torch.count_nonzero(y[0]) == 0
    assert torch.allclose(y[1].float(), w[1].float(), atol=0.002)
    same(gb10.kernels.unpack(p), y)
    ids = torch.tensor([3, 0, 6, 3], device=w.device)
    same(gb10.kernels.unpack(p, ids), y[ids])
    same(p.reference(1, 4), y[1:4])
    same(y.cpu(), p.cpu().reference())


@pytest.mark.parametrize("bits", BITS)
def test_weight_only_repeat(gb10, same, bits):
    w = torch.randn((2, 128, 512), device="cuda", dtype=torch.bfloat16) * 0.03
    state = torch.cuda.get_rng_state()
    p = gb10.pack(w, bits)
    q = gb10.pack(w, bits)
    for a, b in zip(p.buffers(), q.buffers(), strict=True):
        same(a, b)
    same(torch.cuda.get_rng_state(), state)
    baseline = gb10.pack(w, bits, iterations=3, steps=0, starts=1)
    assert (p.reference().float() - w).square().sum() <= (
        baseline.reference().float() - w
    ).square().sum()


@pytest.mark.parametrize(
    "options",
    [
        {"bits": 1},
        {"bits": 5},
        {"bits": 2.0},
        {"group": 16},
        {"group": 127},
        {"steps": 17},
        {"steps": -1},
        {"starts": 0},
        {"starts": 5},
        {"iterations": -1},
        {"iterations": 9},
        {"compact": "yes"},
    ],
)
def test_invalid(gb10, options):
    x = torch.zeros((1, 16, 128), device="cuda", dtype=torch.bfloat16)
    with pytest.raises(ValueError):
        gb10.pack(x, **({"bits": 3} | options))


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -65.0])
def test_nonfinite(gb10, value):
    w = torch.zeros((1, 16, 128), device="cuda", dtype=torch.bfloat16)
    w[0, 0, 0] = value
    with pytest.raises(ValueError):
        gb10.pack(w, 3)


def test_invalid_tensor(gb10):
    x = torch.empty((4, 16, 128), device="cuda", dtype=torch.bfloat16)
    for w in [x.cpu(), x.float(), x[0], x[::2], x[:, :7], x[:, :, :64], x[:0]]:
        with pytest.raises(ValueError):
            gb10.pack(w, 3)


@pytest.mark.parametrize("bits", BITS)
def test_table(gb10, same, bits):
    x = torch.randn((1284, 128), device="cuda", dtype=torch.bfloat16)
    x[0].zero_()
    p = gb10.embedding.pack_embedding(x, bits, x.device)
    assert (
        sum(b.nbytes for b in p.buffers())
        == x.numel() * bits // 8 + 2 * x.size(0) + 4 * 2**bits
    )
    same(p.centroids, -p.centroids.flip(0))
    ids = torch.arange(x.size(0), device=x.device)
    same(p(ids), p.reference(ids))
    assert not p(ids)[0].any()
    ids = ids.view(-1, 4).T
    same(p(ids), p.reference(ids))
    same(p(ids[:0]), p.reference(ids[:0]))
    with pytest.raises(ValueError):
        p(ids.int())
    with pytest.raises(ValueError):
        gb10.embedding.fill(p, x, 4)
    with pytest.raises(ValueError):
        p.train()(ids)
