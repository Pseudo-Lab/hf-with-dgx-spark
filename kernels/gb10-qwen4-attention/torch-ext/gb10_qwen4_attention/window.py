"""Linear attention during verification of one to eight or sixteen decode positions.

For short drafts, save the intermediate states. For deeper drafts, defer the
recurrent write and record only the FP32 factors for the rank-one updates.
A partial commit replays the product and sum in the original order.
All loads and stores of a given recurrent element belong to one program.
"""

import torch
import triton
import triton.language as tl

from . import verify
from .conv import _silu
from .reductions import _columns, _contiguous_squares


@triton.jit
def _window(X, State, W, Table, Y, Copy, D: tl.constexpr, STEM: tl.constexpr = 0):
    col = tl.program_id(0) * 256 + tl.arange(0, 256)
    a = tl.load(State + 4 * col + 1)
    b = tl.load(State + 4 * col + 2)
    c = tl.load(State + 4 * col + 3)
    w = W + 4 * col
    f0 = tl.load(w).to(tl.float32)
    f1 = tl.load(w + 1).to(tl.float32)
    f2 = tl.load(w + 2).to(tl.float32)
    f3 = tl.load(w + 3).to(tl.float32)
    for i in tl.static_range(D):
        d = tl.load(X + col + 8192 * i)
        if i == D - 1:
            dst = State
        else:
            dst = Copy + i * 8192 * 4
        tl.store(dst + 4 * col, a)
        tl.store(dst + 4 * col + 1, b)
        tl.store(dst + 4 * col + 2, c)
        tl.store(dst + 4 * col + 3, d)
        acc = tl.full((256,), 0.0, tl.float32)
        acc = tl.fma(a.to(tl.float32), f0, acc)
        acc = tl.fma(b.to(tl.float32), f1, acc)
        acc = tl.fma(c.to(tl.float32), f2, acc)
        acc = tl.fma(d.to(tl.float32), f3, acc)
        tl.store(Y + col + 8192 * i, _silu(Table, acc))
        # All leaves read the last three tokens of the same stem.
        if STEM == 0 or i < STEM:
            a, b, c = b, c, d


@triton.jit
def _advance(
    X,
    AB,
    State,
    Out,
    Past,
    Lookup,
    Keys,
    Sigmoid,
    C: tl.constexpr,
    D: tl.constexpr,
    DEFER: tl.constexpr,
):
    pid = tl.program_id(0)
    h = pid // (128 // C)
    row = tl.arange(0, 128)
    col = (pid % (128 // C)) * C + tl.arange(0, C)
    off = (h * 128 + row[:, None]) * 128 + col[None, :]
    prev = tl.load(State + off)
    for i in tl.static_range(D):
        index = tl.load(AB + i * 64 + 32 + h).to(tl.uint16, bitcast=True).to(tl.int32)
        beta = tl.load(Sigmoid + index).to(tl.float32)
        a = tl.load(AB + i * 64 + h).to(tl.uint16, bitcast=True).to(tl.int32)
        key_index = tl.load(Keys + a)
        decay = tl.load(Lookup + key_index * 32 + h)
        q = X + i * 8192 + (h // 2) * 128
        k = q + 2048
        qinv = tl.rsqrt(_contiguous_squares(q, 128, 32) + 1e-6)
        kinv = tl.rsqrt(_contiguous_squares(k, 128, 32) + 1e-6)
        query = (tl.load(q + row).to(tl.float32) * qinv) * 0.08838834764831845
        key = tl.load(k + row).to(tl.float32) * kinv
        v = tl.load(X + i * 8192 + 4096 + h * 128 + col).to(tl.float32)
        decayed = prev * decay
        read = _columns(decayed * key[:, None], C)
        delta = (v - read) * beta
        prev = decayed + key[:, None] * delta[None, :]
        if DEFER:
            # One writer per key and decay. Delta occupies disjoint columns.
            record = Past + (i * 32 + h) * 260
            if pid % (128 // C) == 0:
                tl.store(record + row, key)
                tl.store(record + 256, decay)
            tl.store(record + 128 + col, delta)
        elif i == D - 1:
            tl.store(State + off, prev)
        else:
            tl.store(Past + i * 32 * 128 * 128 + off, prev)
        y = _columns(prev * query[:, None], C)
        tl.store(Out + (i * 32 + h) * 128 + col, y)


@triton.jit
def _commit(State, Records, N: tl.constexpr, R: tl.constexpr, LAST: tl.constexpr = -1):
    pid = tl.program_id(0)
    head = pid // (128 // R)
    row = (pid * R) % 128 + tl.arange(0, R)
    col = tl.arange(0, 128)
    off = (head * 128 + row[:, None]) * 128 + col[None, :]
    state = tl.load(State + off)
    for i in tl.static_range(N):
        row_id = LAST if LAST >= 0 and i == N - 1 else i
        record = Records + (row_id * 32 + head) * 260
        key = tl.load(record + row)
        delta = tl.load(record + 128 + col)
        decay = tl.load(record + 256)
        state = state * decay + key[:, None] * delta[None, :]
    tl.store(State + off, state)


def commit(state, records, take, *, _last=None):
    """Apply exactly the accepted prefix, without reconstructing discarded states."""
    if not (
        type(take) is int
        and 1 <= take <= len(records)
        and (
            _last is None
            or (
                type(_last) is int
                and 2 <= take <= 7
                and take - 1 <= _last < len(records) <= 8
            )
        )
        and (len(records) <= 8 or len(records) == 16)
        and records.shape == (len(records), 32, 260)
        and state.shape == (1, 32, 128, 128)
        and state.dtype == records.dtype == torch.float32
        and state.is_cuda
        and state.device == records.device
        and all(x.is_contiguous() and not x.is_neg() for x in (state, records))
    ):
        raise ValueError("Invalid deferred state or prefix")
    _commit[(512,)](
        state,
        records,
        take,
        8,
        -1 if _last is None else _last,
        num_warps=4,
        enable_fp_fusion=False,
    )


def advance(
    qkv,
    ab,
    weight,
    history,
    state,
    coefficients,
    tables,
    *,
    defer=False,
    _buffer=None,
    _carry=False,
    _stem=0,
):
    """Private graph path. Coefficients and activation tables are pre-qualified."""
    n = qkv.size(0)
    if not (
        (1 <= n <= 8 or (n == 16 and defer is True))
        and qkv.shape == (n, 1, 8192)
        and ab.shape == (n, 2, 32)
        and weight.shape == (8192, 1, 4)
        and state.shape == (1, 32, 128, 128)
        and state.dtype == torch.float32
        and history.shape == (1, 8192, 4)
        and all(t.dtype == torch.bfloat16 for t in (qkv, ab, history, weight))
        and all(
            t.is_contiguous() and not t.is_neg() and t.device == qkv.device
            for t in (qkv, ab, weight, state, history)
        )
    ):
        raise ValueError("Expected contiguous, private Qwen4 linear attention state")
    if type(_carry) is not bool or (_carry and (n != 16 or _buffer is not None)):
        raise ValueError("Linked state requires exactly 16 unbuffered steps")
    if type(_stem) is not int or (
        _stem != 0
        and not (
            1 <= _stem <= n - 2
            and n <= 8
            and defer is True
            and (
                _buffer is None
                or (type(_buffer) is verify._Flexible and _stem == n - 2)
            )
            and not _carry
        )
    ):
        raise ValueError(
            "Expected a common prefix and at least two single-token branches"
        )
    filtered = torch.empty_like(qkv)
    if _carry:
        fns, calls = verify._prepare_carry(filtered, coefficients, tables[1])
    outputs = qkv.new_empty((n, 32, 128))
    if _buffer is not None and (
        not defer
        or (n not in (4, 8) and not (type(_buffer) is verify._Flexible and n >= 2))
    ):
        raise ValueError("Invalid deferred window size")
    saved = (
        None
        if _buffer is not None
        else state.new_empty((n, 32, 260) if defer else (n - 1, 32, 128, 128))
    )
    prior = history.new_empty((n - 1, 8192, 4))
    _window[(32,)](
        qkv,
        history,
        weight,
        tables[0],
        filtered,
        prior,
        n,
        _stem,
        num_warps=4,
        enable_fp_fusion=False,
    )
    if _carry:
        following = verify._carry(
            fns, filtered, ab, state, outputs, saved, *coefficients, tables[1]
        )
        calls["carry16"] += 1
        return outputs, prior, saved, following
    if not defer or not verify.advance(
        filtered,
        ab,
        state,
        outputs,
        saved,
        coefficients,
        tables[1],
        buffer=_buffer,
        stem=_stem,
    ):
        if _stem:
            raise RuntimeError("Unavailable exact branch verification")
        if _buffer is not None:
            raise RuntimeError("Unavailable exact deferred window")
        _advance[(256,)](
            filtered,
            ab,
            state,
            outputs,
            saved,
            *coefficients,
            tables[1],
            16,
            n,
            defer,
            num_warps=1,
            enable_fp_fusion=False,
        )
    if defer:
        return outputs, prior, saved
    return outputs, [
        (prior[i].view_as(history), saved[i].view_as(state)) for i in range(n - 1)
    ]


@triton.jit
def _batch_window(X, History, Weight, Table, Y):
    slot = tl.program_id(1)
    _window(
        X + slot * 8192,
        History + slot * (8192 * 4),
        Weight,
        Table,
        Y + slot * 8192,
        None,
        1,
    )


@triton.jit
def _batch_advance(X, AB, State, Out, Lookup, Keys, Sigmoid):
    slot = tl.program_id(1)
    _advance(
        X + slot * 8192,
        AB + slot * 64,
        State + slot * (32 * 128 * 128),
        Out + slot * 4096,
        None,
        Lookup,
        Keys,
        Sigmoid,
        16,
        1,
        False,
    )


def independent(qkv, ab, weight, history, state, coefficients, tables, *, pending=None):
    """One ordered update per independent request. The second grid axis owns the cache."""
    n = qkv.size(0)
    if not (
        2 <= n <= 8
        and qkv.shape == (n, 1, 8192)
        and ab.shape == (n, 2, 32)
        and weight.shape == (8192, 1, 4)
        and history.shape == (n, 8192, 4)
        and state.shape == (n, 32, 128, 128)
        and state.dtype == torch.float32
        and qkv.is_cuda
        and all(t.dtype == torch.bfloat16 for t in (qkv, ab, weight, history))
        and all(
            t.is_contiguous() and not t.is_neg() and t.device == qkv.device
            for t in (qkv, ab, history, weight, state)
        )
    ):
        raise ValueError("Expected a private state for each GB10 request")
    filtered = torch.empty_like(qkv)
    output = qkv.new_empty((n, 32, 128))
    _batch_window[(32, n)](
        qkv, history, weight, tables[0], filtered, num_warps=4, enable_fp_fusion=False
    )
    if pending is not None:
        pending.launch(filtered, ab, state, output, coefficients, tables[1])
        return output
    _batch_advance[(256, n)](
        filtered,
        ab,
        state,
        output,
        *coefficients,
        tables[1],
        num_warps=1,
        enable_fp_fusion=False,
    )
    return output
