"""Wider shared MLP projections keep every per-token gate and router bit."""

import importlib
from types import SimpleNamespace as Box

import pytest
import torch
import torch.nn.functional as F


def module(api):
    return importlib.import_module(api.__name__ + ".shared_panel")


def test_reject_host(kernel):
    panel = module(kernel)
    for n in (0, 1, 16, 24, 32, 64, 128, 129):
        with pytest.raises(ValueError):
            panel.prepare(None, torch.zeros(n, 2048, dtype=torch.bfloat16), None, None)


def make(gb10):
    p = module(gb10)
    dev = torch.device("cuda:0")
    binding = p.gate_kv.qualify(dev)

    def raw(m, k=2048):
        return torch.randn(m, k, device=dev, dtype=torch.bfloat16) / 64

    params = (raw(512), raw(512), raw(256))
    # Tied router scores and one FMA-sensitive lane near underflow.
    router = params[2]
    router[:10] = router[0].clone()
    router[-1].zero_()
    router[-1, :128:32] = router.new_tensor([2.0**-16, 2.0**-17, 0.5, -(2.0**-16)])
    w = raw(2048, 512)
    tile = p.gate_kv.Rows(torch.cat(params), binding)
    assert p.bf16_panel._tags(tile)
    packed = object.__new__(p.gate_kv.Tables)
    op = torch.nn.Module()
    op.shared_expert = Box(down_proj=Box(weight=w))
    op.shared_expert_gate = Box(weight=raw(1))
    packed._ops = {op: tile}
    x = raw(128) * 64
    x[::16].zero_()
    x[1::16].fill_(-0.0)
    x[2::16] *= 2.0**-131
    x[3::16] *= 2.0**26
    x[4::16].zero_()
    x[4::16, :128:32] = 2.0**-133
    table = F.silu(
        torch.arange(65536, dtype=torch.int32, device=dev).short().view(torch.bfloat16)
    )
    return p, packed, op, x, table, params, w


def test_project(gb10, same):
    p, packed, op, x, table, params, w = make(gb10)
    tile = packed[op]

    def linear(z, weight):
        return torch.cat([F.linear(one, weight) for one in z.split(1)])

    gate, up, logits = (linear(x, k) for k in params)
    assert logits[4, -1].view(torch.int16).item() == 1
    shared = F.silu(gate) * up
    down = linear(shared, w)
    for n in (32, 64, 128):
        rows = x[:n]
        y, k = p._gate(tile, rows, table)
        same(k, logits[:n])
        same(y, shared[:n])
        same(p._down(tile, y, w), down[:n])
        before = [p.moe._prepare(op, v, (table,), packed) for v in rows.split(16)]
        now = p.prepare(op, rows, (table,), packed)
        for block, base in zip(now, zip(*before, strict=True), strict=True):
            same(block, torch.cat(base))
    with pytest.raises(ValueError):
        p.prepare(op, x[:16], (table,), packed)
    with pytest.raises(ValueError):
        p.prepare(op, x, (table[:-1],), packed)
    with pytest.raises(ValueError):
        p.prepare(op, x.view(32, -1)[:, ::4], (table,), packed)
    with pytest.raises(ValueError):
        p.prepare(op, x, (table,), None)
    packed[op].high = tile.high[1:]
    with pytest.raises(ValueError):
        p.prepare(op, x, (table,), packed)


def test_capture(gb10, same):
    p, packed, op, x, table, _, _ = make(gb10)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        p.prepare(op, x, (table,), packed)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=stream):
            now = p.prepare(op, x, (table,), packed)
        for _ in range(2):
            x.copy_(torch.roll(x, 1, 0))
            before = [p.moe._prepare(op, v, (table,), packed) for v in x.split(16)]
            g.replay()
            for block, base in zip(now, zip(*before, strict=True), strict=True):
                same(block, torch.cat(base))
    torch.cuda.current_stream().wait_stream(stream)


@pytest.mark.parametrize("width", (32, 64, 128))
def test_coverage(width):
    for rows, outputs, shift in ((1280, 1, 7), (2048, 2, 3)):
        count = width // 16
        total = count * rows // outputs
        assert total % 8 == 0
        mask = (1 << shift) - 1
        pairs = set()
        for warp in range(total):
            tile = (warp >> shift) & (count - 1)
            start = ((warp & mask) + (((warp >> shift) // count) << shift)) * outputs
            for r in range(start, start + outputs):
                assert 0 <= r < rows and 0 <= tile < count
                pairs.add((tile, r))
        assert len(pairs) == count * rows
