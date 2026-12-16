"""All-state Viterbi search at the stored, signed scale, during conversion only."""

import torch


@torch.no_grad()
def encode(x, column, importance, scales, levels, bits, *, paired=True):
    """Return a fresh byte per symbol in 32-column path order.

    The caller supplies the converted FP16 levels and scales as FP32. The
    paired search handles two paths per warp and retraces only the chosen
    seed. Set paired=False for the original one-block-per-path control.
    """
    from . import checks, front

    if (
        type(paired) is not bool
        or type(bits) is not int
        or bits not in (2, 3)
        or x.ndim != 2
        or x.size(1) != 32
        or not 0 < x.numel() < 2**31
        or x.size(0) % 4
        or not x.is_cuda
    ):
        raise ValueError("Expected four 32-symbol GB10 paths per panel")

    for tensor, shape, dtype in (
        (x, x.shape, torch.bfloat16),
        (column, x.shape, torch.float32),
        (importance, x.shape, torch.float32),
        (scales, (x.size(0) // 4,), torch.float32),
        (levels, (16 << bits,), torch.float32),
    ):
        if (
            tensor.shape != shape
            or tensor.dtype != dtype
            or tensor.device != x.device
            or tensor.is_neg()
            or not tensor.is_contiguous()
            or tensor.data_ptr() % tensor.element_size()
        ):
            raise ValueError("Unexpected ring encoder buffer")

    if not checks.supported(x.device):
        raise RuntimeError("Use the pinned GB10 environment for encoding")

    from cuda.bindings import driver as cu

    status, context = cu.cuCtxGetCurrent()
    if status != cu.CUresult.CUDA_SUCCESS or not int(context):
        raise RuntimeError("No current CUDA context")
    _, entries = front._functions(int(context), x.device.index)
    codes = torch.empty(x.shape, dtype=torch.uint8, device=x.device)
    front._launch(
        entries[f"ring_pair{bits}" if paired else f"ring{bits}"],
        x.size(0) // 4 if paired else x.size(0),
        64 if paired else 256,
        x,
        column,
        importance,
        scales,
        levels,
        codes,
    )
    return codes


def refine(x, column, prior, scale, book, bits, symbols):
    """Accept only a strict improvement in the *actual* 128-value reduction.

    Viterbi uses sequential FP32 additions per path. A panel-wide GPU
    reduction can round differently, so compare both decoded panels again.
    """
    from .trellis import _decode, _lanes, _rows

    proposed = encode(
        _lanes(x),
        _lanes(column.expand_as(x)),
        _lanes(prior.expand_as(x)),
        scale.float(),
        book.float(),
        bits,
    ).int()

    def loss(q):
        values = _rows(_decode(q, book, bits, cyclic=True))
        scaled = (values * scale.float()[:, None]).reshape_as(x)
        actual = (scaled * column).bfloat16().float()
        return ((x.float() - actual) * prior).view(-1, 128).square().sum(-1)

    improve = loss(proposed) < loss(symbols)
    return torch.where(improve.repeat_interleave(4)[:, None], proposed, symbols)
