"""CUDA Rust prefill paths after the outer Qwen 4 backend and layout gates."""

import os
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from typing import NamedTuple

import torch
import triton
import triton.language as tl

from . import membership, triangle
from .checks import qualified
from .runtime import supported, tensor

_observation = ContextVar("prefill_operations", default=None)


@contextmanager
def observe(*, attention=True, equations=True, solve=None):
    """Internal ablations. Record only successful calls to the specializations."""
    calls = []
    mark = _observation.set(
        (
            calls,
            {
                "attend": attention,
                "equations": equations,
                "solve": (equations if solve is None else solve),
            },
        )
    )
    try:
        yield calls
    finally:
        _observation.reset(mark)


_capturing_equations = ContextVar("gb10_prefill_capture_equations", default=False)


@contextmanager
def _capture_equations():
    """Only during an owned prefill capture after eager qualification."""
    mark = _capturing_equations.set(True)
    try:
        yield
    finally:
        _capturing_equations.reset(mark)


class _PairTile(NamedTuple):
    """Bind the 16-row grid contract to the only kernel that uses it."""

    function: object


class _ValueTile(NamedTuple):
    """Keep a kernel that reads V in groups of eight with its grid width."""

    function: object
    width: int


# On ten real W3 layers the two-position tile was slower through
# 26,624 tokens and nearly tied at 28,672. Switch at the next sampled
# size. This is an explicit GB10 policy, never a runtime timing loop.
_PAIR_START = 30720
# Eight-key V panels reduce the two-position tile's traffic sooner.
# Preserve the earlier controls for direct comparisons.
_PAIR_START8 = 20480
_pipelined = ContextVar("gb10_pipelined_qsa", default=None)


def _tile_name(tokens):
    return "attend_pairs" if tokens >= _PAIR_START else "attend_bands"


def _tile_name8(tokens):
    return "attend_pairs8" if tokens >= _PAIR_START8 else "attend_bands8"


def _tile_grid(name, fn):
    if name in ("attend_bands8", "attend_pairs8"):
        return _ValueTile(fn, 16 if name == "attend_pairs8" else 32)
    return _PairTile(fn) if name == "attend_pairs" else fn


@contextmanager
def pipelined_qsa(
    enabled=True,
    *,
    skip_empty=False,
    tail=False,
    grouped=False,
    channel_blocks=False,
    prompt_tiles=None,
):
    """Try pipelined Q/K/V reads on GB10 prefill attention launches.

    Count only actual pipeline launches. With skip_empty, omit fully masked
    value panels and interior tiles. Add tail to also try the two sparse
    suffix kernels after an exact prefix match. The defaults keep the
    original suffix kernel. Set grouped to share one key/value tile and
    its selection mask across the eight queries of the same KV head.
    With channel_blocks, finish 32 of each warp's 64 value channels
    at a time while retaining the full reduction for every output.
    Alternatively use prompt_tiles="bands" for a four-position tile
    with a loop over ordered Q/K fragments, "pairs" for two positions
    with a loop over value fragments, or "auto" to switch by length.
    Use "values8" to keep that switch and pack V by groups of eight
    keys, with one zero MMA in each omitted run after a live group.
    Use "adaptive8" for the same V packing with two-position tiles
    starting at 20,480 tokens instead of 30,720.
    The suffix and draft verification paths do not use this switch.
    """
    if not all(
        type(x) is bool for x in (enabled, skip_empty, tail, grouped, channel_blocks)
    ):
        raise TypeError("Pass boolean switches to pipelined_qsa")
    if prompt_tiles is not None:
        if type(prompt_tiles) is not str or prompt_tiles not in (
            "bands",
            "pairs",
            "auto",
            "values8",
            "adaptive8",
        ):
            raise ValueError(
                "Expected bands, pairs, auto, values8, adaptive8 or None for prompt_tiles"
            )
        if not grouped:
            raise ValueError("Prompt tiles require grouped=True")
        if channel_blocks:
            raise ValueError("Choose prompt_tiles or channel_blocks")
    if channel_blocks and not grouped:
        raise ValueError("Channel blocks require grouped=True")
    if grouped and not skip_empty:
        raise ValueError("Grouped queries require skip_empty=True")
    if tail and not skip_empty:
        raise ValueError("Sparse tails require skip_empty=True")
    calls = Counter()
    name = "attend_sparse" if skip_empty else "attend_prefetch"
    if grouped:
        name = "attend_channels" if channel_blocks else "attend_grouped"
    if prompt_tiles is not None:
        name = "attend_" + prompt_tiles
    mark = _pipelined.set((calls, name, tail) if enabled else None)
    try:
        yield calls
    finally:
        _pipelined.reset(mark)


def _full(fn, x):
    # Caller already checked dtype, layout, SDPA backend, causal membership
    # and the base Rust kernel. A separate bit check gates this specialization.
    request = _pipelined.get()
    if request is None:
        return fn
    calls, name, _ = request
    if name == "attend_adaptive8":
        name = _tile_name8(x.size(-2))
    elif name in ("attend_auto", "attend_values8"):
        name = _tile_name(x.size(-2)) + ("8" if name == "attend_values8" else "")
    if qualified(name, x.device):
        fns = membership._loaded(x.device)
        if fns is not None and name in fns:
            calls[name] += 1
            return _tile_grid(name, fns[name])
    return fn


def _tail(fns, x, span):
    request = _pipelined.get()
    if request is not None and request[2]:
        name, width = (
            ("attend_short_tail", 16) if span <= 256 else ("attend_sparse_tail", 32)
        )
        if name in fns and qualified(name, x.device):
            request[0][name] += 1
            return fns[name], width
    return fns["attend_tail"], 32


def _get(name, x):
    watch = _observation.get()
    if watch and not watch[1][name]:
        return None
    if not (
        supported(x)
        and (
            not torch.cuda.is_current_stream_capturing()
            or (name in ("equations", "solve") and _capturing_equations.get())
        )
        and not torch.are_deterministic_algorithms_enabled()
        and qualified(name, x.device)
    ):
        return None
    fns = membership._loaded(x.device)
    if fns is None:
        return None
    if watch:
        watch[0].append(name)
    return fns[name]


@triton.jit(do_not_specialize=["n", "m", "head_stride", "row_stride"])
def _pack(X, Y, n, m, head_stride, row_stride):
    # Each thread moves one adjacent BF16 pair. The last 32-channel block
    # is transposed in 4x4 pairs to feed four K=8 fragments per lane.
    h = tl.program_id(1)
    t = tl.program_id(0) * 4 + tl.arange(0, 4)
    c = tl.arange(0, 128)
    off = h * head_stride + t[:, None] * row_stride + c[None, :]
    x = tl.load(X + off, mask=t[:, None] < n, other=0)
    packed = c % 4 * 4 + c // 4 % 4
    dst = ((h * 8 + c[None, :] // 16) * m + t[:, None]) * 16 + packed[None, :]
    tl.store(Y + dst, x)


@triton.jit(do_not_specialize=["n", "m", "head_stride", "row_stride"])
def _value(X, Y, n, m, head_stride, row_stride, NARROW: tl.constexpr):
    h = tl.program_id(1)
    b = tl.program_id(0) // 8
    r = tl.arange(0, 16)
    t = b * 32 + 2 * r
    c = tl.program_id(0) % 8 * 32 + tl.arange(0, 32)
    src = X + h * head_stride + t[:, None] * row_stride + c[None, :]
    x = tl.load(src, mask=t[:, None] < n, other=0).to(tl.uint16, bitcast=True)
    y = tl.load(src + row_stride, mask=t[:, None] + 1 < n, other=0).to(
        tl.uint16, bitcast=True
    )
    val = x.to(tl.uint32) | (y.to(tl.uint32) << 16)
    if NARROW:
        # One warp loads four adjacent output fragments in one vector.
        # [head, key octet, column // 32, MMA lane, fragment within vector].
        tile = (h * (m // 32) + b) * 4 + r // 4
        lane = (c % 8)[None, :] * 4 + (r % 4)[:, None]
        block = tile[:, None] * 8 + (c // 32)[None, :]
        dst = (block * 32 + lane) * 4 + (c // 8 % 4)[None, :]
    else:
        dst = ((h * (m // 32) + b) * 256 + c[None, :]) * 16 + (r % 4 * 4 + r // 4)[
            :, None
        ]
    tl.store(Y + dst, val)


def prep(q, k, v, bits, *, narrow=False):
    n = q.size(-2)
    m = triton.cdiv(n, 128) * 128

    def pack(x):
        raw = x.view(torch.int32)
        h = raw.size(1)
        y = raw.new_empty((h, 8, m, 16))
        _pack[(m // 4, h)](raw, y, n, m, raw.stride(1), raw.stride(2), num_warps=4)
        return y

    values = bits.new_empty((2, m // 32, 256, 16))
    _value[(m // 4, 2)](v, values, n, m, v.stride(1), v.stride(2), narrow, num_warps=4)
    mask = torch.nn.functional.pad(bits.T, (0, m - n)).contiguous()
    return pack(q), pack(k), values, mask


def _attend(function, q, k, v, bits):
    if isinstance(function, _ValueTile):
        packed = prep(q, k, v, bits, narrow=True)
    else:
        packed = prep(q, k, v, bits)
    m = packed[-1].size(1)
    y = q.new_empty((1, m, 16, 256))
    width = 32
    if isinstance(function, _ValueTile):
        function, width = function
    elif isinstance(function, _PairTile):
        width = 16
        function = function.function
    membership._launch(function, m // width, 128, *packed, y, rows=16)
    return y[:, : q.size(-2)]


def attend(q, k, v, selection, *, layer=None):
    """Called only after passage.eligible, including finite bounds and backend."""
    n = q.size(-2)
    if not (
        isinstance(selection, membership.Membership)
        and selection.matches(n, q.device)
        and 2048 < n <= 32768
        and q.shape == (1, 16, n, 256)
        and k.shape == v.shape == (1, 2, n, 256)
        and all(
            x.device == q.device
            and x.dtype == torch.bfloat16
            and not x.is_neg()
            and x.stride(-1) == 1
            and x.data_ptr() % 4 == 0
            and all(s % 2 == 0 for s in x.stride()[:-1])
            and sum((a - 1) * b for a, b in zip(x.shape, x.stride(), strict=True))
            < 2**31
            for x in (q, k, v)
        )
    ):
        return None
    fn = _get("attend", q)
    if fn is None:
        return None
    if layer is not None:
        from . import anchor

        result = anchor.run(layer, q, k, v, selection.bits)
        if result is not None:
            return result
    return _attend(_full(fn, q), q, k, v, selection.bits)


def _equations(fn, q, k, kb, mq, mk, pair):
    system = torch.empty_like(pair)
    intra = torch.empty_like(pair)
    membership._launch(fn, 32 * q.size(2), 256, q, k, kb, mq, mk, pair, system, intra)
    return system, intra


def equations(q, k, kb, mq, mk, pair, tokens):
    """One unpadded sequence. Mutate only the private scratch produced by _inputs."""
    shape = (1, 32, triton.cdiv(tokens, 64), 64)
    if not (
        256 <= tokens <= 32768
        and torch.get_float32_matmul_precision() == "highest"
        and os.environ.get("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE") != "1"
        and triangle._version()
        and all(
            tensor(t, q.device, torch.float32, (*shape, 128)) and t.data_ptr() % 16 == 0
            for t in (q, k, kb)
        )
        and all(tensor(t, q.device, torch.float32, shape) for t in (mq, mk))
        and tensor(pair, q.device, torch.float32, (*shape, 64))
        and pair.data_ptr() % 16 == 0
    ):
        return None
    fn = _get("equations", q)
    if fn is None:
        return None
    return _equations(fn, q, k, kb, mq, mk, pair)


def _solve(fn, system, b):
    output = b.new_empty((*b.shape[:3], 128, 64))
    membership._launch(fn, 32 * b.size(2), 128, system, b, output)
    return output.transpose(-2, -1)


def solve(system, vb, kb):
    # Caller already qualified the FP32 BMM policy and owns these buffers.
    shape = (1, 32, system.size(2), 64)
    if not (
        4 <= shape[2] <= 512
        and tensor(system, system.device, torch.float32, (*shape, 64))
        and system.data_ptr() % 16 == 0
        and all(
            tensor(b, system.device, torch.float32, (*shape, 128)) for b in (vb, kb)
        )
    ):
        return None
    fn = _get("solve", system)
    if fn is None:
        return None
    return _solve(fn, system, vb), _solve(fn, system, kb)


def check(name, device, generator):
    fns = membership._loaded(device)
    if fns is None:
        return False
    fn = fns[name]

    def data(*shape):
        return torch.randn(*shape, device=device, generator=generator)

    def same(a, b):
        return torch.equal(
            a.contiguous().view(torch.int16), b.contiguous().view(torch.int16)
        )

    if name == "solve":
        for chunks in (4, 17):
            shape = (1, 32, chunks, 64)
            a = data(*shape, 64).mul_(0.125).tril_(-1)
            b = data(*shape, 128)
            b[..., ::7].mul_(0.0)
            expected = torch.linalg.solve_triangular(
                a, b, upper=False, unitriangular=True
            )
            if not expected.transpose(-1, -2).is_contiguous() or not same(
                _solve(fn, a, b), expected
            ):
                return False
        return True
    if name == "equations":
        for chunks in (4, 17):
            shape = (1, 32, chunks, 64)
            q, k, kb = (data(*shape, 128) for _ in range(3))
            mq, mk = (data(*shape) for _ in range(2))
            pair = data(*shape, 64).tril_()
            kt = k.transpose(-1, -2)
            ref = (
                q * mq.unsqueeze(-1),
                k * mk.unsqueeze(-1),
                kb * mq.unsqueeze(-1),
                (kb @ kt) * pair,
                (q @ kt) * pair,
            )
            parts = _equations(fn, q, k, kb, mq, mk, pair)
            if not all(
                same(a, b) for a, b in zip(ref, (q, k, kb, *parts), strict=True)
            ):
                return False
        return True
    from . import passage

    for n in (2049, 2176):
        q, k, v = (data(1, n, h, 256).bfloat16().transpose(1, 2) for h in (16, 2, 2))
        bits = torch.randint(
            -(2**31),
            2**31,
            (n, triton.cdiv(n, 128)),
            dtype=torch.int32,
            device=device,
            generator=generator,
        )
        bits[:, 0] |= 1
        if n == 2176:
            # Exercise FP32 underflow on early rows, with negative
            # rounded BF16 zeros still allowed in the last live tile.
            v[..., ::2] *= 2.0**-132
            v[..., 1::2] *= 2.0**-126
        if name in {
            "attend_sparse",
            "attend_grouped",
            "attend_channels",
            "attend_bands",
            "attend_pairs",
            "attend_bands8",
            "attend_pairs8",
            "attend_short_tail",
            "attend_sparse_tail",
        }:
            # Exercise empty interior tiles, a masked 32-key panel,
            # and both possible signs of a zero in the epilogue.
            bits[:, 1::3] = 0
            bits[:, ::3] &= 0x00FF00FF
        mask = membership.Membership(bits)
        ref = passage.prefill(q, k, v, mask)
        if name in ("attend_short_tail", "attend_sparse_tail"):
            packed = prep(q, k, v, bits)
            m = packed[-1].size(1)
            short = name == "attend_short_tail"
            width = 16 if short else 32
            for start in (m - 128, m - 256) if short else (128, m - 512):
                result = q.new_full((1, m, 16, 256), -1)
                membership._launch(
                    fn,
                    (m - start) // width,
                    128,
                    *packed,
                    result,
                    rows=16,
                    control=start,
                )
                if (result[:, :start] != -1).any().item() or not same(
                    ref[:, start:], result[:, start:n]
                ):
                    return False
        elif not same(ref, _attend(_tile_grid(name, fn), q, k, v, bits)):
            return False
    return True
