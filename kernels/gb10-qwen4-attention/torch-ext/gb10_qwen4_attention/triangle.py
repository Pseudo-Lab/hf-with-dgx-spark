"""Stage BF16 index queries and keys in the order of the pinned FP32 BMM.

For normal finite inputs, each product is exactly representable in FP32.
A fixed, on-device check covers the grouping and order once per backend.
"""

import os
from functools import cache
from importlib.metadata import PackageNotFoundError, version

import torch
import triton
import triton.language as tl

from . import membership
from .checks import qualified
from .runtime import supported, tensor


@triton.jit(do_not_specialize=["n", "stride"])
def _transpose(X, Out, Bad, n, stride, B: tl.constexpr):
    row = tl.program_id(0) * B + tl.arange(0, B)
    j = tl.arange(0, 128)
    raw = tl.load(X + row[:, None] * 128 + j[None, :], mask=row[:, None] < n, other=0.0)
    value = raw.to(tl.float32)
    # Every nonzero in-range BF16 has a quantum of at least 2^-55.
    # Accumulate exactly representable products with no FTZ ambiguity.
    # Check the raw BF16 words to reject subnormals even with FTZ enabled.
    v = raw.to(tl.uint16, bitcast=True) & 0x7FFF
    ok = (v == 0) | ((v >= 0x2780) & (v <= 0x5780))  # 2^-48, 2^48
    tl.store(Bad + tl.program_id(0), tl.max((~ok).to(tl.int32), axis=None))
    tl.store(
        Out + j[:, None] * stride + row[None, :],
        tl.trans(tl.reshape(value, (B, 8, 16)), 2, 1, 0).reshape(128, B),
        mask=row[None, :] < stride,
    )


@triton.jit(do_not_specialize=["n"])
def _valid(Mask, Bad, n, B: tl.constexpr):
    col = tl.program_id(0) * B + tl.arange(0, B)
    val = tl.load(Mask + col, mask=col <= n, other=0)
    tl.store(
        Bad + tl.program_id(0), tl.max(((col <= n) & (val != col)).to(tl.int32), 0)
    )


def _prepare(q, k, mask):
    n = q.shape[1]
    w = k.shape[1]
    rows = triton.cdiv(n, 32) * 32
    width = triton.cdiv(w, 128) * 128
    a = q.new_empty((128, rows * 4), dtype=torch.float32)
    b = k.new_empty((128, width), dtype=torch.float32)
    tile = 32
    qa = triton.cdiv(rows * 4, tile)
    kb = triton.cdiv(width, tile)
    blocks = triton.cdiv(n + 1, 512)
    bad = mask.new_empty(qa + kb + blocks, dtype=torch.int32)
    _transpose[(qa,)](q, a, bad, n * 4, rows * 4, tile)
    _transpose[(kb,)](k, b, bad[qa:], w, width, tile)
    _valid[(blocks,)](mask, bad[qa + kb :], n, 512)
    if bad.amax().item():
        return None
    return a, b


@cache
def _version():
    try:
        return version("nvidia-cublas") == "13.1.1.3"
    except PackageNotFoundError:
        return False


def _score(fns, packed):
    a, b = packed
    rows, width = a.size(1) // 4, b.size(1)
    scores = a.new_empty((rows, width))
    membership._launch(fns["score"], width // 32, 128, a, b, scores, rows=rows // 32)
    return scores


def _mask(fns, scores, n):
    w = (n + 3) // 4
    cap = triton.next_power_of_2(w)
    out = scores.new_empty((n, triton.cdiv(w, 32)), dtype=torch.int32)
    membership._launch(fns[f"merged{cap}"], n, membership._PREFILL[cap], scores, out)
    return membership.Membership(out)


def _check(device, samples):
    # A numerically different algorithm can still return the same top-k.
    # Check every *read* FP32 score before testing tied membership.
    from . import qsa

    fns = membership._loaded(device)
    if fns is None:
        return False
    for n in (2181, 3072):
        w = (n + 3) // 4
        mask = torch.arange(n + 1, device=device)[None, :]
        q = samples(1, n, 4, 128)
        k = samples(1, w, 128)
        q[:, ::13] = 0
        k[:, 16:64] = k[:, :16].repeat(1, 3, 1)
        dot = q.float() @ k.transpose(-1, -2).float().unsqueeze(1)
        ref = dot.relu().sum(-2) / 128**0.5
        layout = _prepare(q, k, mask)
        if layout is None:
            return False
        merged = _score(fns, layout)
        rows = torch.arange(n, device=device)[:, None]
        use = (rows >= 2048) & (
            torch.arange(w, device=device)[None, :] < ((rows + 1) // 4)
        )
        if not torch.equal(
            merged[:n, :w].view(torch.int32)[use], ref[0].view(torch.int32)[use]
        ):
            return False
        selected = _mask(fns, merged, n)
        expected = qsa._selection_mask(qsa._from_heads(dot, mask), n)
        if not torch.equal(selected.expand(0, n, n), expected):
            return False
    return True


def select(q, k, mask):
    """Return private membership only for a complete, contiguous initial prefix."""
    if q.ndim != 4 or not supported(q):
        return None
    n = q.size(1)
    w = (n + 3) // 4
    if not (
        2048 < n <= 32768
        and tensor(q, q.device, torch.bfloat16, (1, n, 4, 128))
        and tensor(k, q.device, torch.bfloat16, (1, w, 128))
        and tensor(mask, q.device, torch.int64, (1, n + 1))
        and not torch.cuda.is_current_stream_capturing()
        and not torch.are_deterministic_algorithms_enabled()
        and torch.get_float32_matmul_precision() == "highest"
        and os.environ.get("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE") != "1"
        and _version()
        and qualified("triangle", q.device)
    ):
        return None
    fns = membership._loaded(q.device)
    if fns is None:
        return None
    layout = _prepare(q, k, mask)
    if layout is None:
        return None
    return _mask(fns, _score(fns, layout), n)
