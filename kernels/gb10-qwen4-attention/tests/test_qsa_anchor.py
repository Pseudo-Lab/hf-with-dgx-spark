"""Packed QSA matching, fresh output storage and suffix rounding."""

from contextvars import copy_context

import pytest
import torch


def test_scope(kernel):
    bank = kernel.anchor
    assert bank._active.get() is None
    with pytest.raises(LookupError), kernel.reuse_qsa() as log:
        obj = bank._active.get()
        assert obj.log is log and not obj.entries
        child = copy_context()
        with pytest.raises(RuntimeError, match="nest"), kernel.reuse_qsa():
            pass
        raise LookupError()
    assert bank._active.get() is None and obj.closed and not obj.entries
    with pytest.raises(RuntimeError, match="Expired"):
        child.run(obj.run, None, 3, None, None)


def test_length_change(kernel):
    assert (
        kernel.anchor._common(None, (torch.empty(2, 256),), (torch.empty(2, 384),)) == 0
    )


def test_tail_dispatch(kernel, monkeypatch):
    p = kernel.prompt
    fns = {"attend_tail": 1, "attend_sparse_tail": 2}
    x = torch.empty(1)
    for bad in ("", 0, None):
        with pytest.raises(TypeError), p.pipelined_qsa(skip_empty=True, tail=bad):
            pass
    with pytest.raises(ValueError, match="skip_empty"), p.pipelined_qsa(tail=True):
        pass
    monkeypatch.setattr(p, "qualified", lambda name, device: False)
    with p.pipelined_qsa(skip_empty=True, tail=True) as hits:
        assert p._tail(fns, x, 512) == (1, 32)
        monkeypatch.setattr(p, "qualified", lambda name, device: True)
        assert p._tail(fns, x, 128) == (1, 32)
        fns["attend_short_tail"] = 3
        with p.pipelined_qsa(skip_empty=True) as none:
            assert p._tail(fns, x, 128) == (1, 32)
            assert not none
        assert not hits
        assert p._tail(fns, x, 128) == (3, 16)
        assert p._tail(fns, x, 256) == (3, 16)
        assert p._tail(fns, x, 384) == (2, 32)
    assert hits == {"attend_sparse_tail": 1, "attend_short_tail": 2}
    assert p._tail(fns, x, 128) == (1, 32)


def _inputs(n):
    q, k, v = (
        torch.randn(1, n, h, 256, dtype=torch.bfloat16, device="cuda").transpose(1, 2)
        for h in (16, 2, 2)
    )
    bits = torch.randint(
        -(2**31), 2**31, (n, (n + 127) // 128), dtype=torch.int32, device="cuda"
    )
    bits[:, 0] |= 1
    return q, k, v, bits


@pytest.mark.parametrize("n", [2049, 2175, 2176, 4097, 8192, 32768])
@torch.inference_mode()
def test_probe_boundary(kernel, gb10, n):
    p = kernel.prompt
    f = p.membership._loaded(torch.device("cuda", 0))["common_qsa"]
    q, k, v, bits = _inputs(n)
    m = (n + 127) // 128 * 128
    old = p.prep(q, k, v, bits)
    assert kernel.anchor._common(f, old, old) == m
    for t in (q, k, v, bits):
        # Last column of all packed rows. For V this includes lane 15
        # of the final pair; for the mask this covers the last plane.
        for r in (0, 127, 128, 129, n - 1):
            idx = (r, -1) if t is bits else (0, -1, r, -1)
            raw = t if t is bits else t.view(torch.int16)
            raw[idx].bitwise_xor_(1)
            current = p.prep(q, k, v, bits)
            assert kernel.anchor._common(f, current, old) == r // 128 * 128
            raw[idx].bitwise_xor_(1)
            del current


@pytest.mark.parametrize("n", [2049, 2176, 2305, 4096])
@pytest.mark.parametrize("mode", ["signed", "mask", "last", "early", "tiny"])
@pytest.mark.parametrize("tail", [False, True])
@torch.inference_mode()
def test_real_tail(kernel, gb10, same, n, mode, tail):
    p = kernel.prompt
    q, k, v, bits = _inputs(n)
    if mode == "tiny":
        v[..., ::2] *= 2.0**-132
        v[..., 1::2] *= 2.0**-126
        bits[:, 1::3] = 0
        bits[:, ::3] &= 0x00FF00FF
    if mode == "signed":
        k[:, 0, 1535, 7] = 0.0

    def run(slot=None):
        selection = p.membership.Membership(bits)
        return p.attend(q, k, v, selection, layer=slot)

    with (
        kernel.reuse_qsa() as log,
        p.pipelined_qsa(tail, skip_empty=tail, tail=tail) as hits,
    ):
        first = run(3)
        same(first, run())
        first.zero_()
        replay = run(3)
        same(replay, run())
        assert replay.data_ptr() != first.data_ptr()
        same(run(7), run())
        if mode == "signed":
            k[:, 0, 1535, 7] = -0.0
            start = 1408
        elif mode == "mask":
            bits[1930, 2] ^= 128
            start = 1920
        elif mode in {"last", "tiny"}:
            v[:, 1, -1, 1] *= -1
            v[:, 1, -1, 1].view(torch.int16).bitwise_xor_(1)
            start = (n - 1) // 128 * 128
        else:
            q[:, 0, 7, 17].view(torch.int16).bitwise_xor_(1)
            start = 0
        got = run(3)
        same(got, run())
        expected = torch.nn.functional.scaled_dot_product_attention(
            q,
            k.repeat_interleave(8, 1),
            v.repeat_interleave(8, 1),
            p.membership.Membership(bits).expand(0, n, n),
            scale=0.0625,
        )
        same(got, expected.transpose(1, 2))
        assert [x.rows for x in log] == [0, n, 0, start]
        assert [x.layer for x in log] == [3, 3, 7, 3]
        m = (n + 127) // 128 * 128
        assert {x.storage for x in log} == {m * 18432 + m * m // 32}
        if tail and start:
            name = "attend_short_tail" if m - start <= 256 else "attend_sparse_tail"
            assert hits[name] == 1
        else:
            assert not hits["attend_short_tail"] and not hits["attend_sparse_tail"]


@torch.inference_mode()
def test_stream_and_gate(kernel, gb10, same, monkeypatch):
    p = kernel.prompt
    q, k, v, bits = _inputs(2577)
    s = p.membership.Membership(bits)
    with kernel.reuse_qsa() as log:
        original = p.attend(q, k, v, s, layer=3)
        p.attend(q, k, v, s, layer=4)
        other = torch.cuda.Stream()
        other.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(other), pytest.raises(RuntimeError, match="stream"):
            p.attend(q, k, v, s, layer=3)
        torch.cuda.current_stream().wait_stream(other)
        monkeypatch.setattr(kernel.anchor, "qualified", lambda *a: False)
        same(p.attend(q, k, v, s, layer=3), original)
    assert len(log) == 1
