"""CUDA Rust exact rows and certification for the packed W4g32 target."""

from importlib import import_module
from types import SimpleNamespace

import pytest
import torch

M = 248320
EOS = (248044, 248046)


def make(api):
    packing = import_module(api.__name__ + ".packing")
    with torch.inference_mode(False), torch.no_grad():
        w = packing.Packed((97, 2560, 2048), 4, 32, "cuda")
        w.low.random_(-(1 << 31), 1 << 31)
        w.scale.uniform_(0.001, 0.009)
        w.bias.uniform_(-0.06, 0.0)
        w.column.uniform_(0.5, 1.5)
        w.column[:, 0] = 1
        for i in (9, 3582, *EOS):
            w.scale.view(M, -1)[i].zero_()
            w.bias.view(M, -1)[i].zero_()
            w.bias.view(M, -1)[i, 0] = 4 if i in EOS else 2
        api.lanes.transform(w)
    return w


def test_rows(gb10, same):
    api = import_module(gb10.__name__ + ".affine_head")
    w = make(gb10)
    frozen = api.stamp(w)
    index = SimpleNamespace(w=w, fresh=lambda: api.stamp(w) == frozen)
    x = torch.randn(8, 2048, device="cuda", dtype=torch.bfloat16)
    full = gb10.lanes.gemv(x, w)
    ids = torch.tensor([0, 15, 16, 2559, 2560, 25000, 248044, M - 1], device=x.device)
    same(api._project(index, x, ids), full.gather(1, ids[:, None]).flatten())
    pool = torch.full((x.size(0) * M,), -1, dtype=torch.int32, device=x.device)
    counter = pool.new_zeros(())
    # An odd tail in the first and in the second grid pass.
    for n in (0, 1, 2, 3, 127, 128, 129, 4095, 4096, 4097, 8407):
        selected = torch.arange(n, device=x.device) * 233 % (8 * M)
        pool[:n].copy_(selected)
        counter.fill_(n)
        out = api._project(index, x, pool, counter)
        assert out.isfinite().sum().item() == n
        same(out.flatten()[selected], full.flatten()[selected])
    counter.fill_(-1)
    assert api._project(index, x, pool, counter).isneginf().all()
    pool[0] = -1
    pool[1] = 8 * M
    counter.fill_(2)
    assert api._project(index, x, pool, counter).isneginf().all()
    for bad in (ids.int(), ids[:7], torch._neg_view(ids), ids.cpu()):
        with pytest.raises(ValueError):
            api._project(index, x, bad)
    for a, b in ((pool[1:], counter), (pool, counter.long()), (pool, counter.view(1))):
        with pytest.raises(ValueError):
            api._project(index, x, a, b)
    with pytest.raises(ValueError):
        api._project(index, x[:4, ::2], ids)
    w.low.add_(1)
    with pytest.raises(ValueError, match="changed"):
        api._project(index, x, ids)


@pytest.mark.parametrize("native", [False, True])
def test_affine_exclusion(gb10, same, native):
    api = import_module(gb10.__name__ + ".winner")
    w = make(gb10)
    with pytest.raises(ValueError, match="grouped"):
        api.Index(w)
    gain = torch.randn(8192, dtype=torch.bfloat16, device="cuda")
    screen = api.Screen(w, gain=gain, native=native)
    assert screen.index.nbytes == (1986560 if native else 271173632) and screen.ready()
    binding = gb10.front.qualify(w.low.device)
    for d in range(1, 9) if native else (*range(1, 9), 16, 32):
        wide = binding if d > 8 else None
        x = torch.randn(d, 1, 2048, device="cuda", dtype=torch.bfloat16)
        screen.prepare(x, wide=wide)
        # Replay with a changed input, including actual ties in both EOS policies.
        x.mul_(-0.5)
        x[0].zero_()
        x[0, 0, 0] = 1
        if d >= 2:
            x[1, 0, 0] = 2.0**34
        if d >= 3:
            x[2].fill_(-0.0)
        if d >= 4:
            x[3].mul_(2.0**-60)
        full = torch.cat([gb10.lanes.gemv(t, w) for t in x.split(8)]).view(d, M)
        est, radius = screen.index.filter(x, wide=wide)
        assert ((est + radius).bfloat16() >= full).all()
        assert ((est - radius).bfloat16() <= full).all()
        kept = screen.select(x).view(d, M)
        live = kept.isfinite()
        count = screen.graphs[d][3]
        assert int(count) == live.sum().item()
        if d >= 2:
            assert live[1].all()
        if d >= 3:
            assert live[2].all()
        same(kept[live], full[live])
        a = full.float()
        b = kept.float()
        for fixed in (False, True):
            if fixed:
                a[:, list(EOS)] = -torch.inf
                b[:, list(EOS)] = -torch.inf
            same(a.argmax(-1), b.argmax(-1))
            assert a[0].argmax().item() == (9 if fixed else EOS[0])
    # No replay can keep an index or target that has changed since capture.
    w.column[0, 0] = 2
    assert not screen.ready()
    with pytest.raises(RuntimeError, match="changed"):
        screen.select(x)
    broken = w.scale
    w.scale = w.scale[:96]
    with pytest.raises(ValueError):
        api.Index(w, gain=gain)
    w.scale = broken


def test_check_layout(kernel):
    api = import_module(kernel.__name__ + ".affine_head")
    w = api.packing.Packed((1, 16, 2048), 4, 32, "meta")
    for broken in (w, None, SimpleNamespace(bits=4, shape=(97, 2560, 2048))):
        with pytest.raises(ValueError):
            api.stamp(broken)
