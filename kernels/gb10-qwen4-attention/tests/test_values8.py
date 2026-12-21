"""Eight-key value panels preserve the original ordered sparse attention."""

import importlib

import pytest
import torch


def prompt(kernel):
    return importlib.import_module(f"{kernel.__name__}.prompt")


@pytest.mark.parametrize(("mode", "cut"), [("values8", 30720), ("adaptive8", 20480)])
def test_values8_dispatch(kernel, monkeypatch, mode, cut):
    p = prompt(kernel)
    fns = {"attend_bands8": 3, "attend_pairs8": 4}
    monkeypatch.setattr(p.membership, "_loaded", lambda _: fns)
    monkeypatch.setattr(p, "qualified", lambda *args: True)

    def select(n):
        return p._full(1, torch.empty(n, 1))

    with kernel.pipelined_qsa(
        skip_empty=True, grouped=True, prompt_tiles=mode
    ) as calls:
        assert select(2049) == select(cut - 1) == p._ValueTile(3, 32)
        assert select(cut) == select(32768) == p._ValueTile(4, 16)
        del fns["attend_pairs8"]
        assert select(32768) == 1
        monkeypatch.setattr(p, "qualified", lambda *args: False)
        assert select(8192) == 1
    assert calls == {"attend_bands8": 2, "attend_pairs8": 2}
    assert select(32768) == 1


def tensors(n):
    def make(h):
        return torch.randn(1, n, h, 256, device="cuda", dtype=torch.bfloat16).transpose(
            1, 2
        )

    return make(16), make(2), make(2)


@pytest.mark.parametrize("n", [1, 7, 8, 31, 32, 127, 128, 129, 257, 2175])
@torch.inference_mode()
def test_values8_packing(kernel, gb10, n):
    p = prompt(kernel)
    q, k, v = tensors(n)
    # Include both zero signs, non-finites and every payload in the largest case.
    payload = torch.arange(v.numel(), device=v.device).short().view(torch.bfloat16)
    v.copy_(payload.view_as(v))
    b = torch.zeros(n, (n + 127) // 128, dtype=torch.int32, device=q.device)
    old = p.prep(q, k, v, b)
    new = p.prep(q, k, v, b, narrow=True)
    for i in (0, 1, 3):
        assert torch.equal(old[i], new[i])
    gold = old[2].view(2, -1, 8, 4, 8, 4, 4).permute(0, 1, 6, 2, 4, 5, 3)
    assert torch.equal(new[2].view_as(gold), gold)


@torch.inference_mode()
def test_values8_all_masks(kernel, gb10, same):
    # Every set of 16 eight-key fragments occurs in a *fully visible*
    # word. Place the even and odd fragments on different query positions.
    p = prompt(kernel)
    base = importlib.import_module(f"{kernel.__name__}.passage")
    n = 65 * 128
    q, k, v = tensors(n)
    v[..., ::4] *= 2.0**-132
    v[..., 1::4] *= 2.0**-126
    v[..., 2::16] = -0.0
    bits = torch.zeros(n, 65, device=q.device, dtype=torch.int32)
    row = torch.arange(n, device=q.device)
    bits[row, row // 128] = (1 << ((row // 4) % 32)).int()
    # 32 groups of four adjacent positions per 128-query block.
    r, col = torch.tril_indices(65, 65, offset=-1, device=q.device)
    t = r.repeat_interleave(32) * 128 + 4 * torch.arange(32, device=q.device).repeat(
        len(r)
    )
    col = col.repeat_interleave(32)
    assert len(t) >= 65536
    ids = torch.arange(len(t), device=q.device, dtype=torch.int32)
    lo = torch.zeros_like(ids)
    hi = torch.zeros_like(ids)
    for j in range(16):
        bit = (ids >> j) & 1
        if j % 2:
            hi |= bit << (2 * j + 1)
        else:
            lo |= bit << (2 * j)
    for i in (0, 2):
        bits[t + i, col] = lo
        bits[t + i + 1, col] = hi
    selection = p.membership.Membership(bits)
    assert base.eligible(q, k, v, selection)
    expected = base.prefill(q, k, v, selection)
    for name in ("attend_bands8", "attend_pairs8"):
        assert p.qualified(name, q.device)
        fn = p._tile_grid(name, p.membership._loaded(q.device)[name])
        same(p._attend(fn, q, k, v, bits), expected)
    # Repeated calls use the context's cached, input-independent check.
    with kernel.pipelined_qsa(
        skip_empty=True, grouped=True, prompt_tiles="values8"
    ) as calls:
        same(p.attend(q, k, v, selection), expected)
    assert calls == {"attend_bands8": 1}


@pytest.mark.parametrize("n", [257, 523])
@torch.inference_mode()
def test_values8_raw(kernel, gb10, n, same):
    # Run directly under Compute Sanitizer without the startup probe.
    p = prompt(kernel)
    q, k, v = tensors(n)
    bits = torch.zeros(n, (n + 127) // 128, dtype=torch.int32, device=q.device)
    t = torch.arange(n, device=q.device)
    bits[t, t // 128] |= (1 << ((t // 4) % 32)).int()
    bits[128:256:4, 0] = (1 << torch.arange(32, device=q.device)).int()
    bits[132::11, 0] |= -2147483647
    v[..., 1::2] *= 2.0**-128
    fns = p.membership._loaded(q.device)
    gold = p._attend(fns["attend"], q, k, v, bits)
    for name in ("attend_bands8", "attend_pairs8"):
        same(p._attend(p._tile_grid(name, fns[name]), q, k, v, bits), gold)
