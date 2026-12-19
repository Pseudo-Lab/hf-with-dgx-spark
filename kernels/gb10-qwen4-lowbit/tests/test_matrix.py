"""Additional decoder specializations. All comparisons are byte-wise."""

import pytest
import torch


@pytest.mark.parametrize(
    "shape", [(8192, 256), (256, 8192), (8192, 2048), (4096, 2048), (2048, 4096)]
)
@pytest.mark.parametrize("exact", [True, False])
def test_projection(gb10, shape, exact, same):
    m, k = shape
    raw = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    chunks = raw.view(gb10.dense.tiled(m, k))
    w = gb10.lossless.encode(chunks) if exact else gb10.pack(chunks, 4, group=32)
    ref = raw if exact else w.reference().view(m, k)
    size = w.nbytes
    if shape not in gb10.dense.HYPER:
        gb10.lanes.transform(w)
        gb10.lanes.transform(w)
    same(w.reference().view(m, k), ref)
    same(gb10.kernels.unpack(w).view(m, k), ref)
    assert size == w.nbytes
    layer = gb10.PackedLinear(w)
    for rows in (1, 1, 1, 2, 17):
        x = torch.randn(1, rows, k, device=w.low.device, dtype=torch.bfloat16)
        same(layer(x), torch.nn.functional.linear(x, ref))


def test_lane_exceptions(gb10, same):
    # Every 16-bit pattern. Check an all-literal and a zero-literal storage.
    u = torch.arange(65536, device="cuda").short().view(torch.bfloat16)
    for raw in (u.view(256, 256).T.contiguous(), u.view(256, 256), torch.zeros_like(u)):
        t = raw.view(1, 32, 2048)
        w = gb10.lossless.encode(t)
        gb10.lanes.transform(w)
        same(w.reference(), t)
        same(gb10.kernels.unpack(w), t)


def test_partial_rounding(gb10, same):
    w = torch.zeros(1, 256, 8192, device="cuda", dtype=torch.bfloat16)
    x = torch.ones((1, 1, 8192), device=w.device, dtype=w.dtype)
    # A small third term survives if the two large terms cancel in the
    # same split; rounding a partial before cancellation erases it.
    w[0, :, 0] = 1.0
    w[0, :, 1] = 2.0**-12
    w[0, torch.arange(256), torch.arange(64, 320)] = -1.0
    ref = torch.nn.functional.linear(x, w.view(256, 8192))
    assert ref[0, 0, 127].item() == 2.0**-12 and ref[0, 0, 128].item() == 0.0
    same(gb10.dense.gemv(x, gb10.lossless.encode(w)), ref)


def test_expert_ties(gb10, same):
    device = torch.device("cuda", torch.cuda.current_device())
    assert gb10.route.qualify(device)
    for scale in (0.0, 1.0, 3.0, 32.0, 1000.0):
        p = (torch.randn(1024, 256, device=device) * scale).round().float().softmax(-1)
        p[-1] = float("nan")
        weights, ids = gb10.route.select(p)
        scores, expected = torch.topk(p, 8, dim=-1)
        same(ids, expected)
        same(weights, (scores / scores.sum(-1, keepdim=True)).bfloat16())
        for row in p.split(1)[::127]:
            gb10.route.compare(row)


@pytest.mark.parametrize("exact", [False, True])
def test_lane_head(gb10, exact):
    device = torch.device("cuda", torch.cuda.current_device())
    gb10.dense.qualify_dense(device, 248320, 2048, exact, True)
