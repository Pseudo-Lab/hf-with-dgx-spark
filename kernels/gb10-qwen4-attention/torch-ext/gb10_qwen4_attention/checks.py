"""One-time backend checks. No model data, global RNG or per-token references."""

from threading import Lock

import torch

_results = {}
_lock = Lock()


def _same(a, b):
    return torch.equal(a.view(torch.int16), b.view(torch.int16))


@torch.inference_mode()
def _check(name, device, batch):
    generator = torch.Generator(device=device).manual_seed(741)

    def samples(*shape):
        return torch.randn(
            *shape, dtype=torch.bfloat16, device=device, generator=generator
        )

    if name == "group_qsa":
        from . import grouped

        return grouped.check(device, generator)
    if name == "batch_delta":
        from . import batch_delta

        return batch_delta.check(device, generator, batch)
    if name == "flex_window":
        from . import verify

        return verify.check_flexible(device, generator)
    if name == "defer_window":
        from . import verify

        return verify.check_deferred(device, generator)
    if name == "carry_window":
        from . import verify

        return verify.check(device, generator, carry=True)
    if name == "buffered_leaves":
        from . import verify

        return verify.check_buffered_leaves(device, generator)
    if name == "leaf_window":
        from . import verify

        return verify.check_leaves(device, generator)
    if name == "rust_window":
        from . import verify

        return verify.check(device, generator)
    if name in ("fused_delta_prepare", "fused_delta_inline", "fused_delta_panels"):
        from . import fused

        return fused.check(
            device,
            generator,
            inline_decay=name == "fused_delta_inline",
            panels=name == "fused_delta_panels",
        )
    if name == "compact_delta":
        from . import checkpoint

        return checkpoint.check(device)
    if name == "delta_equal":
        from . import delta_prefix

        return delta_prefix.check(device, generator)
    if name == "common_qsa":
        from . import anchor

        return anchor.check(device, generator)
    if name in {
        "attend",
        "attend_prefetch",
        "attend_sparse",
        "attend_grouped",
        "attend_channels",
        "attend_bands",
        "attend_pairs",
        "attend_bands8",
        "attend_pairs8",
        "attend_short_tail",
        "attend_sparse_tail",
        "equations",
        "solve",
    }:
        from . import prompt

        return prompt.check(name, device, generator)
    if name == "compact_suffix":
        from . import suffix

        return suffix.check_compact(device, generator)
    if name == "paired_suffix":
        from . import suffix

        return suffix.check_pairs(device, generator)
    if name in {"suffix", "striped"}:
        from . import suffix

        return suffix.check(device, generator, striped=name == "striped")
    if name == "index":
        from . import ranking

        return ranking._check(device, samples)
    if name == "triangle":
        from . import triangle

        return triangle._check(device, samples)
    if name in ("chunk_scan", "rust_scan", "rust_scan_heads"):
        from . import chunk_scan

        return chunk_scan.check(
            device,
            generator,
            rust=name != "chunk_scan",
            head_first=name == "rust_scan_heads",
        )
    if name == "sdpa":
        from .sdpa import _decode

        lengths = (49, 257, 1024) if batch == 8 else (49, 257, 2049, 5121)
        for n in lengths:
            q = samples(batch, 16, 1, 256)
            k, v = samples(batch, 2, n, 256), samples(batch, 2, n, 256)
            rows = torch.arange(batch, device=device)[:, None]
            mask = ((torch.arange(n, device=device) + rows) % 7 != 0).view(
                batch, 1, 1, n
            )
            expected = torch.nn.functional.scaled_dot_product_attention(
                q.view(batch, 2, 8, 256), k, v, mask, scale=0.0625
            )
            if not _same(_decode(q, k, v, mask), expected.reshape(batch, 1, 16, 256)):
                return False
        return True
    if name == "passage":
        from . import passage, qsa

        # Tile 1024 contains the last live key for some queries but is
        # neither the first nor final 128-key tile of the full operation.
        # Sample both sides of the final rounding instruction once per device.
        for n in (2177, 2816):
            q = samples(1, n, 16, 256).transpose(1, 2)
            k = samples(1, n, 2, 256).transpose(1, 2)
            v = samples(1, n, 2, 256).transpose(1, 2)
            scores = samples(1, n, (n + 3) // 4).float()
            indices = qsa._select(scores, torch.arange(n + 1, device=device)[None])
            expected = (
                torch.nn.functional.scaled_dot_product_attention(
                    q,
                    k.repeat_interleave(8, 1),
                    v.repeat_interleave(8, 1),
                    qsa._selection_mask(indices, n),
                    scale=0.0625,
                )
                .transpose(1, 2)
                .contiguous()
            )
            if not _same(passage.prefill(q, k, v, indices), expected):
                return False
        return True
    if name == "shared":
        from .sdpa import _shared

        for t, n in ((128, 256), (512, 2049), (4, 1803)):
            q = samples(1, 16, t, 256)
            k = samples(1, 2, n, 256)
            v = (
                samples(1, n, 2, 256).transpose(1, 2)
                if t == 128
                else samples(1, 2, n, 256)
            )
            mask = (
                torch.arange(n, device=device)[None, :]
                <= torch.arange(n - t, n, device=device)[:, None]
            )[None, None]
            expected = (
                torch.nn.functional.scaled_dot_product_attention(
                    q,
                    k.repeat_interleave(8, 1),
                    v.repeat_interleave(8, 1),
                    mask,
                    scale=0.0625,
                )
                .transpose(1, 2)
                .contiguous()
            )
            if not _same(_shared(q, k, v, mask), expected):
                return False
        return True
    if name == "experts":
        from .experts import _project, _route

        ids = torch.arange(7, -1, -1, device=device).repeat(batch)
        route = _route(ids) if batch >= 3 else None
        for m, k in ((1024, 2048), (2048, 512)):
            weights = samples(8, m, k)
            x = samples(batch if k == 2048 else 8 * batch, k)
            selected = x.repeat_interleave(8, dim=0) if k == 2048 else x
            expected = torch.bmm(weights[ids], selected.unsqueeze(-1)).squeeze(-1)
            if not _same(_project(x, weights, ids, route), expected):
                return False
        return True
    raise ValueError(name)


def qualified(name, device, batch=1):
    key = (name, device, batch)
    if key not in _results:
        if torch.cuda.is_current_stream_capturing():
            return False
        with _lock:
            if key not in _results:
                _results[key] = _check(name, device, batch)
    return _results[key]
