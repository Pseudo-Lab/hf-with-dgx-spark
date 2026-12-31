"""Exact short HC reductions, including signed zero, cancellation and graph reuse."""

from importlib import import_module
from types import SimpleNamespace as NS

import pytest
import torch
from test_row_norm import reference, sample


def matrices(lib, device, signed):
    frag = import_module(lib.__name__ + ".loss_frag")
    m = import_module(lib.__name__ + ".mixer")

    def make(shape):
        raw = torch.randn(shape, device=device, dtype=torch.bfloat16) * 0.012
        raw[:, 0].fill_(-0.0)
        raw[:, 1, ::64] *= 2**8
        raw[:, -1].fill_(0.015625)
        if signed:
            w = m.symmetric.pack(raw)
            w.low.view(-1)[:256].copy_(
                torch.arange(-128, 128, dtype=torch.int8, device=device)
            )
            w.scale.view(torch.int16).flatten()[:5] = torch.tensor(
                [1, 1023, 1024, 1025, 0x7BFF], device=device, dtype=torch.int16
            )
            m.symmetric.transform(w, fragments=True)
        else:
            w = m.lossless.encode(raw)
            frag.transform(w)
        assert m._layout(w, shape, device) and m._tags(w).item()
        return NS(packed=w)

    return NS(
        input_mix_weight_down=make(m._DOWN),
        input_mix_weight_up=make(m._UP),
        block_inject_weight=NS(
            weight=torch.randn(4, 8192, device=device, dtype=torch.bfloat16) * 0.01
        ),
    )


def tables(device):
    codes = (
        torch.arange(65536, dtype=torch.int32, device=device)
        .short()
        .view(torch.bfloat16)
    )
    return torch.nn.functional.silu(codes), codes.sigmoid(), 2 * (codes / 4).sigmoid()


def test_scope(kernel):
    mod = import_module(kernel.__name__ + ".hc_tail")
    with kernel.short_residual():
        assert mod._MODE.get() == "both"
        with pytest.raises(ValueError), kernel.short_residual("norm"):
            pass
    assert mod._MODE.get() is None
    for b in (True, "", [], None, "join"):
        with pytest.raises(ValueError), kernel.short_residual(b):
            pass
    with pytest.raises(ValueError):
        mod._check(torch.zeros(3, 1, 8192, dtype=torch.bfloat16))


@pytest.mark.parametrize("signed", [False, True])
def test_tail(gb10, signed, same):
    mod = import_module(gb10.__name__ + ".hc_tail")
    small = import_module(gb10.__name__ + ".small")
    device = torch.device("cuda", torch.cuda.current_device())
    table = tables(device)
    op = matrices(gb10, device, signed)
    b = gb10.front.qualify(device)
    x = torch.randn(8, 1, 8192, device=device, dtype=torch.bfloat16)
    x[0].fill_(-0.0)
    x[1] *= 2**-125
    x[2, :, ::2] = -x[2, :, 1::2]
    x[3, :, ::11] *= 2**-47
    x[-1] = -x[-2]
    weight = op.block_inject_weight.weight
    weight[0].fill_(-0.0)
    weight[1, ::2] = -weight[1, 1::2]
    weight[2] = weight[3]

    def compare(t, out, weights):
        down = op.input_mix_weight_down.packed
        inner = mod.hyper.block(t, down, act=table[0])
        parts = mod.hyper.block(t, down, partials=True)
        got, raw = mod._prepare(b, t, parts, weight, table[0])
        same(got, inner)
        tmp = torch.empty_like(raw)
        small._blocks[(116, len(t))](
            t, weight, tmp, num_warps=1, enable_fp_fusion=False
        )
        same(raw, tmp)
        f = small.inj(t, weight)
        gate = mod.hyper.block(inner, op.input_mix_weight_up.packed)
        sig = table[1][gate.view(torch.int16).to(torch.int32) & 65535]
        p = (sig.float() * t.float()).bfloat16().float()
        acc = torch.zeros((len(t), 1, 2048), dtype=torch.float32, device=device)
        for chunk in p.chunk(4, dim=-1):
            acc += chunk
        same(out, (torch.where(acc == 0, 0.0, acc) * 0.25).bfloat16())
        same(weights, table[2][f.view(torch.int16).to(torch.int32) & 65535])

    # Eager and repeated graph runs must also observe the changed data.
    for n in range(1, 9):
        t = x[:n].clone()
        compare(t, *mod.project(b, op, t, table))
        graph = torch.cuda.CUDAGraph()
        with gb10.front.observe(graph_only=True) as trace, torch.cuda.graph(graph):
            y, f = mod.project(b, op, t, table)
        assert trace[-2:] == [
            "hc_tail_prepare",
            "hc_tail_i8" if signed else "hc_tail_exact",
        ]
        for alt in (x[:n], torch.randn_like(t), -x[-n:]):
            t.copy_(alt)
            graph.replay()
            compare(t, y, f)
    for bad in (
        x[:0],
        torch.cat((x, x)),
        x.float(),
        x[:, :, :2048],
        x._neg_view(),
        x.view(1, 8, -1),
    ):
        with pytest.raises(ValueError):
            mod.project(b, op, bad, table)
    with pytest.raises(ValueError):
        mod.project(b, op, x, (table[0], table[1][:65535], table[2]))


def test_short_join(gb10, same):
    mod = import_module(gb10.__name__ + ".hc_tail")
    x, y, f, w = sample(8)
    b = gb10.front.qualify(x.device)
    op = NS(hc_norm=NS(weight=w, group_size=2048, eps=1e-6, training=False))
    for n in range(1, 9):
        tensors = x[:n], y[:n], f[:n]
        expected, scaled = reference(*tensors, w)
        out, norm = mod.join(b, op, *tensors)
        same(out, expected)
        same(norm, scaled)
    op.hc_norm.eps = 1e-5
    with pytest.raises(ValueError):
        mod.join(b, op, x, y, f)
