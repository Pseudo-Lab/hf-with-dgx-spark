"""Block long QSA prefill at query boundaries with exact causal prefixes."""

import torch

from . import membership, qsa, sdpa
from .checks import qualified


def safe(q, k, v, indices):
    n = q.size(-2)
    if (
        not 2048 < n <= 32768
        or q.shape != (1, 16, n, 256)
        or k.shape != (1, 2, n, 256)
        or v.shape != k.shape
        or any(
            t.dtype != torch.bfloat16
            or t.stride(-1) != 1
            or t.is_neg()
            or not t.is_cuda
            or t.device != q.device
            or t.data_ptr() % 16
            or t.stride(-2) % 8
            for t in (q, k, v)
        )
        or torch.are_deterministic_algorithms_enabled()
        or torch.cuda.is_current_stream_capturing()
    ):
        return False
    # The first test also rules out arbitrary or noncausal indexer hooks.
    # Fewer padded tiles must not be used to hide a NaN or an overflow.
    if isinstance(indices, membership.Membership):
        # The expander masks every key beyond its query by construction.
        if not indices.matches(n, q.device):
            return False
        good = True
    else:
        if (
            indices.dtype != torch.int32
            or indices.device != q.device
            or not indices.is_contiguous()
            or indices.shape != (1, n, 2051)
            or indices.is_neg()
        ):
            return False
        pos = torch.arange(n, dtype=torch.int32, device=q.device)
        good = (indices.amax(-1) <= pos).all() & (indices.amin() >= -1)
    for t in q, k, v:
        lo, hi = torch.aminmax(t)
        good = good & (lo >= -4294967296.0) & (hi <= 4294967296.0)
    return bool(good)


def _backend(q, k, v, use):
    return torch._fused_sdp_choice(q, k, v, use, scale=0.0625) == int(
        torch.nn.attention.SDPBackend.EFFICIENT_ATTENTION
    )


def _tiles(n, chunk):
    # Efficient attention combines a final block with a different FP32 FMA.
    # Any live key in an intermediate block must remain intermediate even
    # when all future keys are masked. Leave one extra 128-key block when available.
    if type(chunk) is not int or chunk not in (256, 512, 1024, 2048):
        raise ValueError("Use aligned QSA blocks")
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        yield start, end, min(end + 128, n)


def eligible(q, k, v, selection, chunk=1024):
    if not safe(q, k, v, selection):
        return False
    n = q.size(-2)
    mask = torch.empty((1, 1, 1, n), device=q.device, dtype=torch.bool).expand(
        1, 1, n, n
    )
    if not _backend(
        q, k[:, :1].expand(1, 16, -1, -1), v[:, :1].expand(1, 16, -1, -1), mask
    ):
        return False
    for begin, end, length in _tiles(n, chunk):
        if not _backend(
            q[:, :, begin:end].view(2, 8, end - begin, 256),
            k[:, :, :length].transpose(0, 1).expand(2, 8, -1, -1),
            v[:, :, :length].transpose(0, 1).expand(2, 8, -1, -1),
            mask[:, :, : end - begin, :length],
        ):
            return False
    return qualified("passage", q.device)


def prefill(q, k, v, indices, chunk=1024):
    n = q.size(-2)
    y = q.new_empty((1, n, 16, 256))
    for start, end, length in _tiles(n, chunk):
        if isinstance(indices, membership.Membership):
            live = indices.expand(start, end, length)
        else:
            live = qsa._selection_mask(indices[:, start:end], length)
        y[:, start:end] = sdpa._shared(
            q[:, :, start:end], k[:, :, :length], v[:, :, :length], live
        )
    return y
