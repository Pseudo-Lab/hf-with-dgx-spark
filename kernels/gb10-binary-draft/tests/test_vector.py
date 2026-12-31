"""One proposal position in native MTP. Arithmetic oracle uses no packed tensors."""

import pytest
import torch


def quantized(values, top):
    x = values.float().unflatten(-1, (-1, 128))
    scale = (x.abs().amax(-1) / top).clamp_min(1e-12)
    v = (x.abs() / scale[..., None] + 0.5).floor().clamp_max(top)
    return x.sign() * v, scale


def expected(x, w, ids, bits, width):
    if ids is not None:
        w = w.index_select(0, ids)
    a, sa = quantized(x.view(-1, x.size(-1)), 127)
    b, sb = quantized(w, 2 ** (bits - 1) - 1)
    # Integer products remain exactly representable in FP32.
    grouped = (a[:, None] * b).sum(-1) * (sa[:, None] * sb)
    parts = torch.zeros_like(grouped[..., :width])
    for column in grouped.split(width, -1):
        parts.add_(column)
    total = torch.zeros_like(parts[..., 0])
    for column in parts.unbind(-1):
        total.add_(column)
    return total.bfloat16()


@pytest.mark.kernels_ci
@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize(
    "shape,rows,width",
    [
        ((8192, 2048), 1, 4),
        ((2048, 4096), 1, 8),
        ((256, 1024, 2048), 1, 4),
        ((256, 2048, 512), 8, 2),
    ],
)
def test_vector(gpu, bits, shape, rows, width):
    w = torch.randn(*shape, dtype=torch.bfloat16, device="cuda")
    w[..., 0, :] = 0
    w[..., 1, 0::2] = -9
    w[..., 1, 1::2] = 4.5
    op = gpu.prepare_mtp_projection(w, bits=bits)
    assert isinstance(op, gpu.DraftVector)
    assert op.nbytes == w.numel() * bits // 8 + w.numel() // 128 * 4
    x = w.new_empty((rows * shape[-1] + 1,))[1:].view(rows, -1).normal_()
    x[0, :128] = 0
    x[0, 128:256] = 4.5
    x[0, 128] = -9
    ids = (
        torch.tensor([23, 255, 17, 98, 14, 0, 200, 209], device="cuda")
        if len(shape) == 3
        else None
    )

    def check(out):
        gold = expected(x, w, ids, bits, width)
        assert out.shape == gold.shape and out.dtype == torch.bfloat16
        assert torch.equal(out.view(torch.int16), gold.view(torch.int16))

    check(op(x, ids))
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        op(x, ids)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=stream):
            got = op(x, ids)
        for scale in (0, 2**-44, 2**19):
            x.normal_().mul_(scale)
            if ids is not None:
                ids.copy_(ids.roll(1))
            g.replay()
            check(got)
    torch.cuda.current_stream().wait_stream(stream)
    with pytest.raises(ValueError):
        op(x, None if ids is not None else x)
    if ids is not None:
        with pytest.raises(ValueError):
            op.project_batch(w.new_zeros((8, 1, op.k)))
        for bad in [ids[:7], ids.cpu(), ids.int(), ids.repeat(2)[::2]]:
            with pytest.raises(ValueError):
                op(x, bad)
        # No unchecked address even if a caller violates the ID contract.
        assert torch.equal(op(x, ids + 256), op(x, ids))


def test_bad_vector(gpu):
    w = torch.ones(2048, 4096, dtype=torch.bfloat16, device="cuda")
    for args in [
        w.T,
        w.float(),
        w.cpu(),
        w[:128],
        w[:, ::2],
        w * torch.nan,
        w * torch.inf,
    ]:
        with pytest.raises(ValueError):
            gpu.prepare_mtp_projection(args)
    for bits in (0, 1, 3, 4.0, True):
        with pytest.raises(ValueError):
            gpu.prepare_mtp_projection(w, bits=bits)
    op = gpu.prepare_mtp_projection(w)
    x = w[:1]
    for bad in (x.cpu(), x.float(), w[:2], w[0], x[:, :-1]):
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


@pytest.mark.kernels_ci
@pytest.mark.parametrize("shape", [(8192, 2048), (2048, 4096)])
@pytest.mark.parametrize("bits", [4, 8])
def test_independent_lanes(gpu, shape, bits):
    weights = torch.randn(*shape, dtype=torch.bfloat16, device="cuda")
    op = gpu.prepare_mtp_projection(weights, bits=bits)
    size = op.nbytes
    work = torch.cuda.Stream()
    work.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(work):
        for n in (4, 8):
            x = weights.new_empty(n * op.k + 1)[1:].view(n, 1, op.k).normal_()

            def check(y, x=x):
                expected = torch.cat([op(piece) for piece in x.split(1)])
                assert y.shape == expected.shape and y.dtype == torch.bfloat16
                assert torch.equal(y.view(torch.int16), expected.view(torch.int16))

            check(op.project_batch(x))
            check(op.project_batch(x.squeeze(1)).unsqueeze(1))
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=work):
                projected = op.project_batch(x)
            for scale in (0.0, 1.0, 2**-44, 2**19):
                x.normal_().mul_(scale)
                x[0, 0, :128].fill_(-0.0)
                x[1, 0, 128:256].fill_(3.5)
                x[1, 0, 128] = -7.0
                g.replay()
                check(projected)
            del projected, g
    torch.cuda.current_stream().wait_stream(work)
    assert op.nbytes == size
    for bad in (
        x[0],
        x[:5],
        x[:7],
        x[::2],
        x.float(),
        x.cpu(),
        x[..., ::2],
        x.expand(-1, 2, -1).contiguous(),
        x.unsqueeze(2),
    ):
        with pytest.raises(ValueError):
            op.project_batch(bad)
    with torch.enable_grad(), pytest.raises(ValueError):
        op.project_batch(x)
    op.scales.add_(1.0)
    with pytest.raises(ValueError):
        op.project_batch(x)


@pytest.mark.kernels_ci
@pytest.mark.parametrize("shape", [(256, 1024, 2048), (256, 2048, 512)])
@pytest.mark.parametrize("bits", [4, 8])
def test_independent_routes(gpu, shape, bits):
    w = torch.randn(*shape, dtype=torch.bfloat16, device="cuda")
    op = gpu.prepare_mtp_projection(w, bits=bits)
    size = op.nbytes
    del w
    work = torch.cuda.Stream()
    work.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(work):
        for n in (4, 8):
            x = torch.randn(
                1 + n * op.inputs * op.k, device="cuda", dtype=torch.bfloat16
            )[1:].view(n * op.inputs, op.k)
            ids = torch.randint(0, 256, (n, 8), device="cuda")

            def check(y, x=x, ids=ids, n=n):
                expected = torch.cat(
                    [
                        op(piece, route)
                        for piece, route in zip(x.chunk(n), ids, strict=True)
                    ]
                )
                assert y.shape == (8 * n, op.rows) and y.dtype == torch.bfloat16
                assert torch.equal(y.view(torch.int16), expected.view(torch.int16))

            check(op.project_routes(x, ids))
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=work):
                y = op.project_routes(x, ids)
            for scale in (1.0, 0.0, 2**-44, 2**21):
                ids.random_(0, 256)
                ids[:, 0].zero_()
                ids[:, -1].fill_(255)
                ids[1].copy_(ids[0])
                x.normal_().mul_(scale)
                x[0, :128].fill_(-0.0)
                x[1, ::2].fill_(3.5)
                x[1, 128] = -7.0
                g.replay()
                check(y)
            ids.fill_(1)
            g.replay()
            check(y)
            del g, y
    torch.cuda.current_stream().wait_stream(work)
    assert size == op.nbytes
    for a, b in (
        (x[1:], ids),
        (x[::2], ids[::2]),
        (x, ids[:1]),
        (x[: 2 * op.inputs], ids[:2]),
        (x, ids.flatten()),
        (x, ids.int()),
        (x, ids.cpu()),
        (x, ids.t()),
        (x.float(), ids),
        (x.view(8, op.inputs, -1), ids),
        (x.cpu(), ids),
    ):
        with pytest.raises(ValueError):
            op.project_routes(a, b)
    with pytest.raises(ValueError):
        op(x, ids)
    with torch.enable_grad(), pytest.raises(ValueError):
        op.project_routes(x, ids)
    op.words.zero_()
    with pytest.raises(ValueError):
        op.project_routes(x, ids)
