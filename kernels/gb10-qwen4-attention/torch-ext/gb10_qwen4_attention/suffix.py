"""Exact sparse decode with a private device length and an SFU softmax."""

from contextlib import contextmanager
from contextvars import ContextVar

import torch

from . import membership, segmented, watch
from .checks import qualified
from .runtime import supported, tensor

_mode = ContextVar("observe_sparse_decode", default=None)


_compact = ContextVar("gb10_compact_suffix", default=None)
_compact_width = ContextVar("gb10_compact_query_width", default=2)


@contextmanager
def compact_suffix(*, width=2):
    """Load 16-byte vectors from aligned Q and ordinary 16K/32K key caches.

    A paired short graph has priority. Only graph construction is affected.
    Width controls only 16-row verification at a 32K reservation.
    The list records the cache size and query count of each enabled call.
    """
    if type(width) is not int or width not in (2, 4, 8):
        raise ValueError("Expected 2, 4 or 8 independent QSA rows")
    seen = []
    current = _compact_width.set(width)
    token = _compact.set(seen)
    try:
        yield seen
    finally:
        _compact.reset(token)
        _compact_width.reset(current)


def _use_compact(q, k, cap, striped, paired):
    return (
        _compact.get() is not None
        and cap in (16384, 32768)
        and not striped
        and not paired
        and not q.data_ptr() % 16
        and not k.data_ptr() % 16
    )


_paired = ContextVar("gb10_paired_suffix", default=None)


@contextmanager
def paired_suffix():
    """Use two-query K/V tiles for dense-layout 16-row ranked verification.

    This scopes graph construction only. Replaying a graph has no Python
    side effects. The returned list records the capacities actually used.
    """
    seen = []
    saved = _paired.set(seen)
    try:
        yield seen
    finally:
        _paired.reset(saved)


def _use_pairs(d, striped):
    return d == 16 and not striped and _paired.get() is not None


@contextmanager
def observe(*, prior=False, split=False, stripes=None, previous=False, gathered=None):
    """Track graph construction only. There are no host callbacks on replay."""
    calls = []
    marker = _mode.set((prior, calls, split, stripes, previous, gathered))
    try:
        yield calls
    finally:
        _mode.reset(marker)


def split_ranked():
    """Reproduce two eight-position index updates for comparisons."""
    mark = _mode.get()
    return mark is not None and mark[2]


def attend(q, k, v, positions, mask, unsafe, *, striped=False):
    mark = _mode.get()
    if mark and mark[0]:
        return None
    d, device, cap = q.size(0), q.device, k.size(-2)
    if not (
        (1 <= d <= 8 or d == 16)
        and cap in (4096, 8192, 16384, 32768)
        and supported(q)
        and not torch.are_deterministic_algorithms_enabled()
        and tensor(q, device, torch.bfloat16, (d, 1, 16, 256))
        and tensor(k, device, torch.bfloat16, (1, 2, cap, 256))
        and tensor(v, device, torch.bfloat16, (1, 2, cap, 256))
        and tensor(positions, device, torch.int64, (d,))
        and tensor(unsafe, device, torch.bool, (cap,))
        and tensor(mask, device, torch.bool, (d, cap))
        and q.data_ptr() % 4 == 0
        and k.data_ptr() % (16 if striped else 4) == 0
        and v.data_ptr() % 16 == 0
        and qualified("striped" if striped else "suffix", device)
    ):
        return None
    f = membership._loaded(device)
    if f is None:
        return None
    paired = _use_pairs(d, striped)
    if paired:
        if not qualified("paired_suffix", device):
            raise RuntimeError("The two-row CUDA Rust suffix failed qualification")
        _paired.get().append(cap)
    compact = _use_compact(q, k, cap, striped, paired)
    if compact:
        if not qualified("compact_suffix", device):
            raise RuntimeError("The compact CUDA Rust suffix failed qualification")
        _compact.get().append((cap, d))
    result = _apply(
        f,
        q,
        k,
        v,
        positions,
        mask,
        unsafe,
        striped=striped,
        paired=paired,
        compact=compact,
    )
    if mark:
        mark[1].append((cap, d))
        if striped and mark[3] is not None:
            mark[3].append((cap, d))
    return result


def _gather_width(cap, striped):
    """Use a compact list of four-key groups on long striped caches."""
    mode = _mode.get()
    if not striped or (mode and mode[4]):
        return 0
    return {16384: 4, 32768: 2}.get(cap, 0)


def _apply(
    f,
    q,
    k,
    v,
    positions,
    mask,
    unsafe,
    *,
    striped=False,
    verify_width=None,
    paired=False,
    compact=False,
):
    d, cap = mask.shape
    # Keep FP32 tiles hot across both the value product and ordered sum.
    # Choose from the reservation (never synchronise the GPU for a length).
    width = 2 if cap == 32768 or (cap == 16384 and d >= 4) else min(d, 8)
    if compact:
        if (
            paired
            or striped
            or verify_width is not None
            or cap not in (16384, 32768)
            or q.data_ptr() % 16
            or k.data_ptr() % 16
        ):
            raise ValueError(
                "Compact attention requires aligned Q and ordinary 16K or 32K K"
            )
        # All query rows own their FP32 partials. Width changes only
        # how many independent rows execute before the ordered reduction.
        width = _compact_width.get() if d == 16 and cap == 32768 else 2
    if paired:
        if striped or d != 16 or verify_width:
            raise ValueError("Two-row attention requires 16 queries and unstriped K")
        width = 16
    # One validity check per query for the entire block, including the
    # two-row inner slices at large capacities. Do not combine masks
    # across queries, even if the four-token group IDs agree.
    read = watch.choose(q, unsafe, mask, positions, False)
    gather = _gather_width(cap, striped) if verify_width is None else verify_width
    if compact:
        gather = 4
    if gather and (
        not (striped or compact)
        or gather not in (2, 4)
        or not read.is_contiguous()
        or read.data_ptr() % 4
    ):
        raise ValueError(
            "Gathered attention requires four-byte aligned fresh flags and a supported K layout"
        )
    output = torch.empty_like(q)
    for i in range(0, d, width):
        part = slice(i, i + width)
        _tiles(
            f,
            q[part],
            k,
            v,
            positions[part],
            mask[part],
            read[part],
            output[part],
            striped=striped,
            gather=gather,
            paired=paired,
            compact=compact,
        )
    return output


def _tiles(
    f,
    q,
    k,
    v,
    positions,
    mask,
    read,
    output,
    *,
    striped=False,
    gather=0,
    paired=False,
    compact=False,
):
    d, cap = mask.shape
    rows = cap // 128
    logits = q.new_empty((d, 16, cap), dtype=torch.float32)
    scales = logits.new_empty((d, 16, rows))
    sums = logits.new_empty((d, rows, 16, 4))
    peaks = torch.empty_like(scales)
    maxima = torch.empty_like(scales)
    partial = logits.new_empty((d, rows, 16, 256))
    alpha = logits.new_empty((d, 16))
    if paired:
        name = "query_pairs"
    elif gather:
        name = "query_transpose4" if compact else f"query_gather{gather}"
        mark = _mode.get()
        if not compact and cap >= 16384 and mark and mark[5] is not None:
            mark[5].append((cap, d, gather))
    else:
        name = "query_striped" if striped else "query_tiles"
    membership._launch(
        f[name],
        d // 2 if paired else d if gather else rows,
        32 * gather if gather else 128,
        q,
        k,
        mask,
        read,
        positions,
        logits,
        peaks,
        rows=2,
        planes=min(rows, 64) if paired else rows if gather else d,
        control=cap if paired else None,
    )
    segmented._prefix[(16, d)](
        peaks, maxima, positions, cap, num_warps=4, enable_fp_fusion=False
    )
    membership._launch(
        f["value_pairs" if paired else "value_tiles"],
        d // 2 if paired else rows,
        128,
        logits,
        maxima,
        v,
        read,
        positions,
        scales,
        sums,
        partial,
        rows=2,
        planes=min(rows, 64) if paired else d,
        control=cap if paired else None,
    )
    opt = {"num_warps": 1, "enable_fp_fusion": False}
    segmented._denominator[(1, d)](sums, scales, alpha, positions, cap, **opt)
    segmented._ordered[(8, 16, d)](
        partial, alpha, scales, output, positions, cap, **opt
    )


def check(device, generator, *, striped=False):
    from . import causal

    f = membership._loaded(device)
    if f is None:
        return False
    cap = 4096

    def data(*shape):
        return torch.randn(
            *shape, dtype=torch.bfloat16, device=device, generator=generator
        )

    k, v = (data(1, 2, cap, 256) for _ in range(2))
    unsafe = k.new_zeros((cap,), dtype=torch.bool)
    for n, d in ((cap, 3), (2064, 2), (2055, 16), (129, 4)):
        # The boundary at 128 changes the final FP32 epilogue.
        q = data(d, 1, 16, 256)
        pos = torch.arange(n - d, n, device=device)
        mask = torch.rand((d, cap), device=device, generator=generator) < 0.15
        mask[:, 0] = True
        mask[0, :128] = False
        k[:, :, n:] = torch.nan
        v[:, :, n:] = torch.nan
        watch.mark(k, v, unsafe, None, cap)
        expected = causal.attend(q, k, v, pos, mask)
        physical = k
        if striped:
            physical = torch.empty_like(k)
            watch._write(physical, k)
        for size in (0, 2, 4) if striped else (0,):
            got = _apply(
                f, q, physical, v, pos, mask, unsafe, striped=striped, verify_width=size
            )
            if not torch.equal(got.view(torch.int16), expected.view(torch.int16)):
                return False
    return True


def check_pairs(device, generator):
    """Qualify both sides of a per-row 128-key boundary, once per device."""
    f = membership._loaded(device)
    if f is None:
        return False

    def sample(*shape):
        return torch.randn(
            *shape, device=device, dtype=torch.bfloat16, generator=generator
        )

    cap, d = 4096, 16
    q = sample(d, 1, 16, 256)
    k = sample(1, 2, cap, 256)
    v = sample(1, 2, cap, 256)
    mask = torch.rand((d, cap), device=device, generator=generator) < 0.31
    mask[:, 0] = True
    pos = torch.arange(2047, 2047 + d, device=device)
    k[:, :, 2047 + d :] = torch.nan
    v[:, :, 2047 + d :] = torch.nan
    unsafe = mask.new_empty((cap,))
    watch.mark(k, v, unsafe, None, cap)
    expected = _apply(f, q, k, v, pos, mask, unsafe)
    got = _apply(f, q, k, v, pos, mask, unsafe, paired=True)
    return torch.equal(got.view(torch.int16), expected.view(torch.int16))


def check_compact(device, generator):
    """Compare raw bits before first use, including a partial four-key group."""
    f = membership._loaded(device)
    if f is None:
        return False

    def sample(*shape):
        return torch.randn(
            *shape, device=device, dtype=torch.bfloat16, generator=generator
        )

    cap, d = 16384, 3
    q = sample(d, 1, 16, 256)
    k = sample(1, 2, cap, 256)
    v = sample(1, 2, cap, 256)
    mask = torch.rand((d, cap), device=device, generator=generator) < 0.14
    mask[:, 0] = True
    mask[1, 128:256] = False
    pos = torch.arange(8190, 8190 + d, device=device)
    k[:, :, 8190 + d :] = torch.nan
    v[:, :, 8190 + d :] = torch.nan
    unsafe = mask.new_empty((cap,))
    watch.mark(k, v, unsafe, None, cap)
    expected = _apply(f, q, k, v, pos, mask, unsafe)
    actual = _apply(f, q, k, v, pos, mask, unsafe, compact=True)
    return torch.equal(actual.view(torch.int16), expected.view(torch.int16))
