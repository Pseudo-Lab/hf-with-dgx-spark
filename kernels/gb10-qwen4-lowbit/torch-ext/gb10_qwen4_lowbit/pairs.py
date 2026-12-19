"""Project multiple positions with independent, ordered FP32 accumulators.

Only for the internal, qualified Qwen 4 weight layout. We can group
positions from one verification block or from unrelated batches without
reducing across them. The row order is the caller's order.
"""

import torch

from . import lanes

WIDTHS = {2048: (6, 8, 10, 12, 16), 4096: (4, 6, 8, 10, 12, 16)}
# (input features, position count) -> (channels per half-warp, warps).
# The six-position QKV shape amortizes extra accumulators over four tiles.
# Keep the one-channel path for the smaller Z projection and narrow widths.
GROUPS = {
    (2048, 6): (4, 1),
    (2048, 8): (2, 4),
    (2048, 10): (2, 2),
    (2048, 12): (4, 1),
    (2048, 16): (4, 4),
    (4096, 8): (2, 8),
}
NAMES = tuple(
    f"project{bits}_k{k}_d{d}"
    for bits in (4, 8, 12)
    for k in WIDTHS
    for d in WIDTHS[k]
    if not (bits == 4 and d == 4)
) + tuple(f"project4_k{k}_d{d}x{r}" for (k, d), (r, _) in GROUPS.items())


def _plan(bits, tiles, m, k, width, grouped=True):
    key = f"project{bits}_k{k}_d{width}"
    if bits != 4:
        return key, tiles * m // 4, 64, 1
    group = GROUPS.get((k, width)) if grouped else None
    if group is None or (width == 6 and tiles != 4):
        return key, m // 8, 128, tiles
    channels, warps = group
    span = 2 * channels * warps
    if m % span:
        # The public layout is aligned to 16 rows, including tiny probes.
        span = 16
    return f"{key}x{channels}", m // span, (span // channels) * 16, tiles


def _pack(x, n, k, width, bits):
    # Pack one or four pairs per memory transaction. A partial vector
    # only adds lanes inside this linear operation, never cache positions.
    vector = (width == 16 and bits != 11) or (
        bits == 4 and (width == 8 or width == 12 or (width == 10 and k == 4096))
    )
    return _pack_words(x, n, k, width, 8 if vector else 2)


def _pack_words(x, n, k, width, size):
    width = ((width + size - 1) // size) * size
    raw = x.view(n, k)
    if width != n:
        raw = torch.nn.functional.pad(raw, (0, 0, 0, width - n))
    return raw.view(-1, size, k).transpose(1, 2).contiguous()


def _pointers(w):
    if w.bits == 4:
        return w.scale, w.bias, w.column
    if w.bits == 12:
        return w.high, w.tags, w.literals
    # Only the scale pointer is read in the signed byte specialization.
    return w.scale, w.scale, w.scale


def shape(bits, k, n):
    if bits == 4 and n < 6:
        return None
    if bits not in (4, 8, 12) or k not in WIDTHS or not WIDTHS[k][0] <= n <= 16:
        return None
    return next(count for count in WIDTHS[k] if count >= n)


def _project(binding, x, w, width, *, grouped=True):
    tiles, m, k = w.shape
    n = x.numel() // k
    if not (
        getattr(w, "lane_words", False)
        and x.is_contiguous()
        and not x.is_neg()
        and x.dtype == torch.bfloat16
        and x.shape[-1] == k
        and x.is_cuda
        and x.device == w.low.device
        and width == shape(w.bits, k, n)
        and m % 16 == 0
        and (w.bits != 4 or (w.scale.dtype == torch.float16 and w.group == 32))
        and (tiles * m) * k < 2**31
    ):
        raise ValueError("Expected qualified BF16 input rows in lane order")
    _, functions, launch = binding
    packed = _pack(x, n, k, width, w.bits)
    result = x.new_empty((width, tiles * m))
    key, blocks, threads, rows = _plan(w.bits, tiles, m, k, width, grouped)
    args = (packed, w.low, *_pointers(w), result)
    launch(functions[key], blocks, threads, *args, rows=rows)
    return result[:n].view(*x.shape[:-1], tiles * m)


def project(binding, x, w):
    if w.bits == 11:
        return w.linear(x)
    d = x.numel() // w.shape[2]
    width = shape(w.bits, w.shape[2], d)
    if width is not None and binding is not None:
        return _project(binding, x, w, width)
    if d <= 8:
        return lanes.gemv(x, w)
    if w.bits == 4:
        t, m, _ = w.shape
        return lanes._baseline(x, w, x.new_empty((*x.shape[:-1], t * m)))
    return torch.cat([lanes.gemv(p, w) for p in x.chunk(2)])


def _vocab32(binding, x, w):
    """The single-group ABI also accepts small tiles for qualification."""
    if x.shape not in ((32, 2048), (32, 1, 2048)):
        raise ValueError("Expected 32 independent BF16 rows")
    return _vocab4_groups(binding, x, w)


def _vocab4_groups(binding, x, w, *, interleaved=False):
    """Write 1..4 groups directly into disjoint slices of a private BF16 result."""
    from . import front
    from .packing import Packed

    if type(interleaved) is not bool:
        raise ValueError("Expected a boolean vocabulary grid option")
    if type(w) is not Packed or binding is None:
        raise ValueError("Expected a bound affine W4 projection")
    n, m, k = w.shape
    if not (
        k == 2048
        and 1 <= n <= 97
        and 16 <= m <= 2560
        and m % 16 == 0
        and w.bits == 4
        and w.group == 32
        and getattr(w, "lane_words", False)
        and x.ndim in (2, 3)
        and x.size(0) in (32, 64, 96, 128)
        and (not interleaved or (m == 2560 and x.size(0) == 128))
        and x.shape[1:] in ((2048,), (1, 2048))
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and x.is_cuda
        and not x.is_neg()
    ):
        raise ValueError(
            "Expected 32, 64, 96 or 128 independent BF16 rows and W4g32 lane weights"
        )
    for buf, shape, dtype in (
        (w.low, (n, m, 256), torch.int32),
        (w.scale, (n, m, 64), torch.float16),
        (w.bias, (n, m, 64), torch.float16),
        (w.column, (n, 2048), torch.float16),
    ):
        if not (
            buf.shape == shape
            and buf.dtype == dtype
            and buf.device == x.device
            and buf.is_contiguous()
            and not buf.is_neg()
            and buf.data_ptr() % buf.element_size() == 0
        ):
            raise ValueError("Invalid W4 storage for the full head")
    _, functions, launch = binding
    scores = x.new_empty((*x.shape[:-1], n * m))
    width, warps = (128, 2) if interleaved else (32, 1)
    key = f"vocab4_d{width}"
    for source, block in zip(x.split(width), scores.split(width), strict=True):
        packed = _pack_words(source, width, k, width, 16)
        if packed.data_ptr() % 32:
            raise ValueError("Expected aligned 32-byte input vectors")
        front._hit(key)
        launch(
            functions[key],
            (m // (8 * warps)) * (width // 32),
            32 * warps,
            packed,
            w.low,
            w.scale,
            w.bias,
            w.column,
            block,
            rows=n,
        )
    return scores


def _vocab12(binding, x, w, *, interleaved=False):
    """Restore a private Verbatim head, including raw high-byte exceptions."""
    from . import front
    from .lossless import Verbatim

    if type(interleaved) is not bool:
        raise ValueError("Expected a boolean vocabulary grid option")
    d = 128 if interleaved else 32
    if type(w) is not Verbatim or binding is None:
        raise ValueError("Expected an interleaved lossless projection")
    n, m, k = w.shape
    if not (
        k == 2048
        and 1 <= n <= 97
        and 16 <= m <= 2560
        and m % 16 == 0
        and w.bits == 12
        and w.group == 128
        and getattr(w, "lane_words", False)
        and not getattr(w, "fragment_words", False)
        and (not interleaved or m == 2560)
        and x.shape in ((d, k), (d, 1, k))
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and x.is_cuda
        and not x.is_neg()
        and type(w.literals) is torch.Tensor
    ):
        raise ValueError(f"Expected {d} contiguous BF16 rows and lossless lane weights")
    count = n * m * k
    size = w.literals.numel()
    if size % 128 or size > count:
        raise ValueError("Invalid exception storage")
    for buf, numel, dtype in (
        (w.low, count, torch.uint8),
        (w.high, count // 8, torch.int32),
        (w.tags, count // 128, torch.int32),
        (w.literals, size, torch.uint8),
    ):
        if not (
            buf.shape == (numel,)
            and buf.dtype == dtype
            and buf.device == x.device
            and buf.is_contiguous()
            and not buf.is_neg()
            and buf.data_ptr() % 4 == 0
        ):
            raise ValueError("Invalid lossless vocabulary storage")
    # The two warmup calls and the graph use the same immutable tensors.
    # Do not perform a device-to-host read during CUDA graph capture.
    if not torch.cuda.is_current_stream_capturing() and not bool(
        ((w.tags >= -(size // 128)) & (w.tags <= 127)).all()
    ):
        raise ValueError("Invalid lossless exception offset")
    packed = _pack_words(x, d, k, d, 16)
    if packed.data_ptr() % 32:
        raise ValueError("Expected aligned 32-byte input vectors")
    out = x.new_empty((*x.shape[:-1], n * m))
    _, handles, launch = binding
    # The distributed BF16 path fits two warps per block, including
    # the smallest 16-row tile used at qualification.
    warps, channels, panels = (2, 8, 4) if interleaved else (2, 4, 1)
    key = f"vocab12_d{d}"
    front._hit(key)
    launch(
        handles[key],
        m // (channels * warps) * panels,
        32 * warps,
        packed,
        w.low,
        w.high,
        w.tags,
        w.literals,
        out,
        rows=n,
    )
    return out


def vocabulary(binding, op, parts, *, interleaved=False):
    from .dense import PackedLinear

    if not (
        type(op) is PackedLinear
        and not op.training
        and op._signature() == op._storage
        and op.packed.shape == (97, 2560, 2048)
    ):
        raise ValueError("Expected the full Qwen4 output matrix")
    if type(interleaved) is not bool:
        raise ValueError("Expected a boolean vocabulary grid option")
    if op.packed.bits == 12:
        rows = torch.cat(parts)
        if interleaved:
            return _vocab12(binding, rows, op.packed, interleaved=True)
        if rows.size(0) not in (32, 64, 96, 128):
            raise ValueError("Use groups of 32 independent lossless rows")
        results = [_vocab12(binding, block, op.packed) for block in rows.split(32)]
        return results[0] if len(results) == 1 else torch.cat(results)
    return _vocab4_groups(binding, torch.cat(parts), op.packed, interleaved=interleaved)


def forward(binding, op, parts):
    if len(parts) == 1:
        return (project(binding, parts[0], op.packed),)
    return project(binding, torch.cat(parts), op.packed).chunk(2)


def check(binding, values):
    from . import lossless, packing, symmetric

    for k, widths in WIDTHS.items():
        x = values(16, 1, k)
        t = values(4, 16, k)
        t[0, 1, 4] = 2**25
        regular = t.clamp(-6, 6)
        for w in (
            lossless.encode(t),
            symmetric.pack(regular),
            packing.pack(regular, 4, group=32, steps=1, starts=1),
        ):
            lanes.transform(w)
            expected = torch.cat([lanes.gemv(v, w) for v in x.split(8)])
            if w.bits in (4, 12) and k == 2048:
                project_head = _vocab12 if w.bits == 12 else _vocab32
                wide = project_head(binding, torch.cat((x, x.flip(0))), w)
                gold = torch.cat((expected, expected.flip(0)))
                if not torch.equal(wide.view(torch.int16), gold.view(torch.int16)):
                    return False
            for d in widths:
                if shape(w.bits, k, d) is None:
                    continue
                baseline = expected[:d]
                for grouped in (True, False) if w.bits == 4 else (True,):
                    actual = _project(binding, x[:d], w, d, grouped=grouped)
                    if not torch.equal(
                        baseline.view(torch.int16), actual.view(torch.int16)
                    ):
                        return False
    return True
