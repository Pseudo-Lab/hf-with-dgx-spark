"""Every reused DeltaNet prefix must preserve BF16 and FP32 words."""

from contextvars import copy_context

import pytest
import torch


def _views(x):
    return tuple(
        t.reshape(1, x.size(1), -1, 128) for t in x.split((2048, 2048, 4096), -1)
    )


def test_dense_views(kernel):
    x = torch.arange(8192 * 5, dtype=torch.int32).bfloat16().view(1, 5, 8192)
    q, k, v = _views(x)
    unwrap = kernel.delta_prefix._qkv
    assert torch.equal(unwrap(q, k, v), x[0])
    assert unwrap(k, q, v) is None
    assert unwrap(q, k, v.clone()) is None
    assert unwrap(q, k.clone(), v) is None
    gapped = torch.empty(1, 5, 8193, dtype=x.dtype)
    assert unwrap(*_views(gapped[:, :, :8192])) is None
    shifted = torch.empty(1 + 5 * 8192, dtype=x.dtype)[1:].view_as(x)
    assert unwrap(*_views(shifted)) is None


@pytest.mark.parametrize("value", [-1, True, None, 1.25])
def test_invalid_limits(kernel, value):
    with (
        pytest.raises(ValueError, match="nonnegative"),
        kernel.reuse_delta(max_bytes=value),
    ):
        pass


def test_scope(kernel):
    a = kernel.delta_prefix
    assert a._active.get() is None
    with pytest.raises(LookupError), kernel.reuse_delta(max_bytes=0) as log:
        bank = a._active.get()
        ctx = copy_context()
        assert bank.log is log
        assert kernel.chunk_scan._active.get() is not None
        with pytest.raises(RuntimeError, match="nest"), kernel.reuse_delta(max_bytes=0):
            pass
        raise LookupError()
    assert kernel.chunk_scan._active.get() is None
    assert a._active.get() is None and bank.closed and not bank.entries
    with pytest.raises(RuntimeError, match="Expired"):
        ctx.run(bank.apply, 0, None, None, None)


def _sample(n):
    x = torch.randn(1, n, 8192, device="cuda", dtype=torch.bfloat16)
    g = -torch.rand(1, n, 32, device="cuda") * 0.125
    beta = torch.rand(1, n, 32, device="cuda", dtype=torch.bfloat16)
    return x, g, beta


def _run(kernel, data, idx=0, state=None):
    x, g, beta = data

    def fallback(*args, **kwargs):
        raise AssertionError("Unsupported test inputs")

    return kernel.prefill.prefill(
        fallback,
        *_views(x),
        g,
        beta,
        initial_state=state,
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
        _slot=idx,
    )


@pytest.mark.parametrize("n", [1024, 1025, 1087, 1088, 2047, 2048, 4097, 8192, 30720])
@torch.inference_mode()
def test_saved_and_edited(kernel, gb10, same, n):
    data = _sample(n)
    p = (n - 320) // 64 * 64
    amount = kernel.delta_prefix._storage(p)
    refs = [_run(kernel, data)]
    # Delete seven positions and change the last token's value plane.
    changed = tuple(t[:, :-7].clone() for t in data)
    changed[0][:, -1, 4096:].neg_()
    refs.append(_run(kernel, changed))
    with kernel.rust_scan() as scans, kernel.reuse_delta(max_bytes=amount) as log:
        first = _run(kernel, data)
        bank = kernel.delta_prefix._active.get()
        entry = bank.entries[0]
        assert sum(t.nbytes for t in (*entry.inputs, entry.out, entry.state)) == amount
        assert bank.available == 0
        for out, gold in zip(first, refs[0], strict=True):
            same(out, gold)
            out.zero_()
        again = _run(kernel, changed)
        for out, gold in zip(again, refs[1], strict=True):
            same(out, gold)
        assert scans == {"delta_scan": 3}
        assert [t.action for t in log] == ["save", "hit"]
        assert log[1].rows == p
        # Another layer cannot evict or reuse the private checkpoint.
        other = _run(kernel, data, idx=1)
        assert log[2].action == "budget" and log[2].storage == 0
        same(other[0], refs[0][0])
        same(other[1], refs[0][1])
    assert bank.closed and not bank.entries


@pytest.mark.parametrize(
    "plane,index", [(0, 0), (0, 2048), (0, 8191), (1, 31), (2, 31)]
)
@torch.inference_mode()
def test_single_bit(kernel, gb10, same, plane, index):
    data = _sample(1089)
    raw = data[plane].view(torch.int32 if plane == 1 else torch.int16)
    raw[0, 767, index] = 0
    with kernel.reuse_delta(max_bytes=1 << 28) as log:
        _run(kernel, data)
        raw[0, 767, index].bitwise_xor_(-(2**31) if plane == 1 else -(2**15))
        got = _run(kernel, data)
        assert log[-1].action == "changed"
    for v, w in zip(got, _run(kernel, data), strict=True):
        same(v, w)


@torch.inference_mode()
def test_cumulative_and_guards(kernel, gb10, same):
    data = _sample(2048)
    short = tuple(t[:, :1024] for t in data)
    zero = torch.zeros(1, 32, 128, 128, device="cuda")
    with kernel.reuse_delta(max_bytes=1 << 28) as log:
        _run(kernel, data, state=zero)
        assert not log
        _run(kernel, data)
        _run(kernel, short)
        entry = kernel.delta_prefix._active.get().entries[0]
        entry.inputs[3].view(torch.int32).flatten()[-1].bitwise_xor_(1)
        result = _run(kernel, data)
        with kernel.prompt.observe(solve=False):
            _run(kernel, data, idx=1)
        assert [rec.action for rec in log] == ["save", "short", "changed", "backend"]
    for v, w in zip(result, _run(kernel, data), strict=True):
        same(v, w)
