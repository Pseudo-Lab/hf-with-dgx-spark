"""The gate and K/V paths share a warp layout, never a reduction across tokens."""

import importlib
import itertools
from types import SimpleNamespace as Box

import pytest
import torch
import torch.nn.functional as F


def module(api):
    return importlib.import_module(api.__name__ + ".gate_kv")


@pytest.mark.parametrize("rows", [1152, 1280, 1664])
def test_exponent_lane_order(kernel, rows):
    ops = module(kernel)
    raw = torch.arange(rows * 2048, dtype=torch.int32).view(rows, 2048)
    weights = ops._shuffle(raw)
    assert torch.equal(ops._restore(weights), raw)
    # The exponent tile's two half-rows are interlaced again on read.
    view = weights.view(-1, 2, 8, 16, 8, 2, 4, 2).permute(0, 3, 4, 1, 2, 6, 5, 7)
    ordered = view.reshape(-1, 8, 2, 32, 2, 2).permute(0, 1, 3, 4, 2, 5)
    assert torch.equal(
        ordered.reshape(rows, 8, 32, 8), raw.view(rows, 8, 8, 32).transpose(2, 3)
    )


@pytest.mark.parametrize("rows", [1152, 1280, 1664])
def test_projection_round_trip(gb10, same, rows):
    mod = module(gb10)
    binding = mod.qualify(torch.device("cuda:0"))
    weight = torch.full((rows, 2048), 0.015625, dtype=torch.bfloat16, device="cuda")
    weight.view(torch.int16).flatten()[:65536] = torch.arange(
        65536, device="cuda"
    ).short()
    packed = mod.Rows(weight, binding)
    assert packed.literals.numel() > 0
    same(packed.matrix(), weight)
    assert packed.nbytes == rows * 2048 * 23 // 16 + packed.literals.nbytes


def table():
    bits = torch.arange(65536, device="cuda").short().view(torch.bfloat16)
    return F.silu(bits)


@pytest.mark.parametrize("rows", [1152, 1280, 1664])
def test_widths_and_guards(gb10, rows, same):
    mod = module(gb10)
    binding = mod.qualify(torch.device("cuda:0"))
    w = torch.randn(rows, 2048, dtype=torch.bfloat16, device="cuda") / 64
    w[-13:] = w[-1:].clone()
    w[0].zero_()
    rows_op = mod.Rows(w, binding)
    activation = table() if rows == 1280 else None
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        x = torch.randn(16 * 2048 + 1, dtype=w.dtype, device="cuda")[1:].view(16, 2048)

        def linear(v):
            return torch.cat([F.linear(t, v) for t in x.split(1)])

        a, b, extra = [linear(p) for p in w.split((512, 512, rows - 1024))]
        gold = F.silu(a) * b if rows == 1280 else torch.cat([a, b], dim=-1)
        for n in range(1, 17):
            y, z = rows_op.project(x[:n], activation)
            same(y, gold[:n])
            same(z, extra[:n])
            if activation is not None:
                scores, ids = importlib.import_module(gb10.__name__ + ".route").select(
                    z.float().softmax(-1)
                )
                top, idx = extra[:n].float().softmax(-1).topk(8)
                same(ids, idx)
                same(scores, (top / top.sum(-1, keepdim=True)).bfloat16())
    torch.cuda.current_stream().wait_stream(stream)
    for bad in (
        x[:0],
        x.repeat(2, 1),
        x.cpu(),
        x.float(),
        x[:, 1:],
        x[::2],
        x.view(16, 1, 2048),
    ):
        with pytest.raises(ValueError):
            rows_op.project(bad, activation)
    with pytest.raises(ValueError):
        rows_op.project(x, None if activation is not None else table())
    if activation is not None:
        for bad in (activation[:-1], activation.float(), activation.cpu()):
            with pytest.raises(ValueError):
                rows_op.project(x, bad)


@pytest.mark.parametrize("rows", [1152, 1280, 1664])
def test_subnormal_products(gb10, rows, same):
    """Keep the two half-ulp ties in the same lane, with both signs."""
    mod = module(gb10)
    binding = mod.qualify(torch.device("cuda:0"))
    w = torch.zeros((rows, 2048), dtype=torch.bfloat16, device="cuda")
    x = w.new_zeros(16, 2048)
    vals = list(itertools.permutations([2.0**-16, 2.0**-17, 0.5, -(2.0**-16)]))
    indices = torch.arange(0, 128, 32, device=w.device)
    w[:, indices] = w.new_tensor(vals).repeat((rows + 23) // 24, 1)[:rows]
    x[:, indices] = w.new_tensor(
        [2.0**-133, -(2.0**-133), 2.0**-132, -(2.0**-132)] * 4
    ).unsqueeze(1)
    weights = mod.Rows(w, binding)
    parts = w.split((512, 512, rows - 1024))
    a, b, tail = (torch.cat([F.linear(t, part) for t in x.split(1)]) for part in parts)
    assert a[0, 0].view(torch.int16).item() == 1
    assert a[1, 0].view(torch.int16).item() == -32767
    # A negative control with an explicit FP32 product temporary.
    # The same four nonzero summands now round to positive zero.
    acc = w.new_zeros((), dtype=torch.float32)
    for pos in range(0, 128, 32):
        acc = acc + x[0, pos].float() * w[0, pos].float()
    assert acc.bfloat16().view(torch.int16).item() == 0
    activation = table() if rows == 1280 else None
    head = F.silu(a) * b if activation is not None else torch.cat((a, b), dim=1)
    for n in range(1, 17):
        y, z = weights.project(x[:n], activation)
        same(y, head[:n])
        same(z, tail[:n])


def test_invalid_gate_weights(kernel):
    mod = module(kernel)
    with pytest.raises(ValueError):
        mod.Rows(torch.empty(1280, 2048, dtype=torch.bfloat16), None)
    with pytest.raises(ValueError):
        mod.matrix(
            Box(
                shared_expert=Box(
                    gate_proj=Box(weight=torch.ones(1)),
                    up_proj=Box(weight=torch.ones(1)),
                ),
                gate=Box(weight=torch.ones(1)),
            )
        )


def test_reject_rebound_tiles(kernel):
    # Keep this CPU-only. Substituting an equally sized buffer must still
    # invalidate any graph that captured its previous address.
    mod = module(kernel)
    owner = object.__new__(mod.Tables)

    def entry():
        w = torch.nn.Module()
        w.register_buffer("low", torch.zeros(8, dtype=torch.int32))
        return w

    owner._ops = {k: entry() for k in range(50)}
    owner._owners = tuple(owner._ops.items())
    owner._tensors = tuple(
        (w._buffers, "low", w.low, w.low.data_ptr(), w.low._version)
        for w in owner._ops.values()
    )
    assert owner.ready()
    original = owner._ops[2]
    owner._ops[2] = entry()
    assert not owner.ready()
    owner._ops[2] = original
    assert owner.ready()
    original.low = original.low.clone()
    assert not owner.ready()
