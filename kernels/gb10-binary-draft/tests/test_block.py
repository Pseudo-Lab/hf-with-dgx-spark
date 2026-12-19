"""GB10 tests against an independently grouped, unpacked integer product."""

import pytest
import torch


def integers(x, bound):
    u = x.float().reshape(-1, x.shape[-1] // 128, 128)
    scale = (u.abs().amax(-1) / bound).clamp_min(1e-12)
    codes = (u.abs() / scale[..., None] + 0.5).floor().clamp_max(bound)
    return u.sign() * codes, scale


def independent(x, w, bits):
    # Every integer product and any partial sum fits in FP32. These tensors
    # have no dependency on the MMA layout or the stored proposal scales.
    a, s = integers(x, 127)
    b, t = integers(w, (1 << (bits - 1)) - 1)
    dot = torch.bmm(a.transpose(0, 1), b.permute(1, 2, 0))
    v = dot * (s.T[:, :, None] * t.T[:, None, :])
    width = 4 if w.shape[1] == 2048 and len(w) >= 8192 else 8
    parts = torch.zeros_like(v[:width])
    for i in range(0, len(v), width):
        parts.add_(v[i : i + width])
    result = torch.zeros_like(parts[0])
    for p in parts:
        result.add_(p)
    return result.bfloat16().view(*x.shape[:-1], len(w))


def same(y, gold):
    assert y.dtype == gold.dtype == torch.bfloat16
    assert y.shape == gold.shape
    assert torch.equal(y.view(torch.int16), gold.view(torch.int16))


@pytest.mark.kernels_ci
@pytest.mark.parametrize("bits", (4, 8))
@pytest.mark.parametrize(
    "shape", ((16, 2048), (2048, 2048), (12288, 2048), (2048, 4096), (2048, 6144))
)
def test_projection(gpu, bits, shape):
    w = torch.randn(*shape, device="cuda", dtype=torch.bfloat16)
    w[::3] *= -1
    w[1].zero_()
    w[2].fill_(-0.0)
    w[3, 1::3].fill_(2**-60)
    x = w.new_empty((1, 8, w.shape[1])).normal_()
    x[0, 0] = 0
    x[0, 1].fill_(-9.0)
    x[0, 1, 1::2] = 4.5
    x[0, 2] *= 2**-56
    x[0, 3] *= 2**20
    op = gpu.prepare_block_linear(w, bits=bits)
    assert isinstance(op, gpu.BlockLinear)
    assert op.nbytes == w.numel() * bits // 8 + w.numel() // 128 * 4
    same(op(x), independent(x, w, bits))


@pytest.mark.parametrize("bits", (4, 8))
def test_block_graph(gpu, bits):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), torch.inference_mode():
        source = torch.randn(80, 2048, device="cuda", dtype=torch.bfloat16)
        t = source.new_empty(8 * 2048 + 1)[1:].view(8, 2048)
        t.copy_(source[:8])
        op = gpu.prepare_block_linear(source, bits=bits)
        op(t)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=stream):
            y = op(t)
        for block in source.split(8):
            t.copy_(block)
            g.replay()
            same(y, independent(t, source, bits))
    torch.cuda.current_stream().wait_stream(stream)


def test_block_reject(gpu):
    w = torch.randn(48, 2048, dtype=torch.bfloat16, device="cuda")
    for bad in [
        w[:17],
        w.t(),
        w.float(),
        w[:, ::2],
        w.cpu(),
        w * torch.inf,
        w * torch.nan,
    ]:
        with pytest.raises(ValueError):
            gpu.prepare_block_linear(bad)
    for bits in (0, 1, 3, 4.0, True, 16):
        with pytest.raises(ValueError):
            gpu.prepare_block_linear(w, bits=bits)
    op = gpu.prepare_block_linear(w)
    x = w[:8]
    for bad in [x.cpu(), w[:7], w[:9], x.float(), w[:16:2], x.flatten()]:
        with pytest.raises(ValueError):
            op(bad)
    with torch.enable_grad(), pytest.raises(ValueError):
        op(x)
    op.train()
    with pytest.raises(ValueError):
        op(x)
    op.eval()
    op.words.zero_()
    with pytest.raises(ValueError):
        op(x)
    op = gpu.prepare_block_linear(w)
    op.warps = 4
    with pytest.raises(ValueError):
        op(x)
