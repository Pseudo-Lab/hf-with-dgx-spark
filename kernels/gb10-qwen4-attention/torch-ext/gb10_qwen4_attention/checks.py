"""One-time backend checks. No model data, global RNG or per-token references."""

from threading import Lock

import torch

_results = {}
_lock = Lock()


def _same(a, b):
    return torch.equal(a.view(torch.int16), b.view(torch.int16))


@torch.inference_mode()
def _check(name, device):
    generator = torch.Generator(device=device).manual_seed(741)

    def samples(*shape):
        return torch.randn(
            *shape, dtype=torch.bfloat16, device=device, generator=generator
        )

    if name == "sdpa":
        from .sdpa import _decode

        for n in (49, 257, 2049, 5121):
            q = samples(1, 16, 1, 256)
            k, v = samples(1, 2, n, 256), samples(1, 2, n, 256)
            mask = (torch.arange(n, device=device) % 7 != 0).view(1, 1, 1, n)
            expected = torch.nn.functional.scaled_dot_product_attention(
                q.view(1, 2, 8, 256), k, v, mask, scale=0.0625
            )
            if not _same(_decode(q, k, v, mask), expected.reshape(1, 1, 16, 256)):
                return False
        return True
    if name == "experts":
        from .experts import _project

        ids = torch.arange(7, -1, -1, device=device)
        for m, k in ((1024, 2048), (2048, 512)):
            weights = samples(8, m, k)
            x = samples(1 if k == 2048 else 8, k)
            selected = x.expand(8, k).contiguous()
            expected = torch.bmm(weights[ids], selected.unsqueeze(-1)).squeeze(-1)
            if not _same(_project(x, weights, ids), expected):
                return False
        return True
    raise ValueError(name)


def qualified(name, device):
    key = (name, device)
    if key not in _results:
        if torch.cuda.is_current_stream_capturing():
            return False
        with _lock:
            if key not in _results:
                _results[key] = _check(name, device)
    return _results[key]
