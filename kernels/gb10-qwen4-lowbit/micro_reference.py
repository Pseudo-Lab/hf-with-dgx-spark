"""Independent CPU encoder and MXFP4 error reference used outside inference."""

import numpy as np
import torch


def cpu_encoder(weights):
    """Enumerate every signed level in each parity class and each of 16 scales.

    The number of rows can be restricted to audit a packed tile. Fix the
    FP32 accumulation and tie order (slot, then scale) to match the codec.
    """
    if (
        weights.dtype != torch.bfloat16
        or weights.device.type != "cpu"
        or weights.ndim != 3
    ):
        raise ValueError("Use a CPU BF16 panel")
    S = (12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 64, 80, 112, 160)
    G = (4, 12, 20, 29, 40, 52, 68, 90)
    e, m, k = weights.shape
    if not (0 < e <= 256 and m > 0 and m % 16 == 0 and k > 0 and k % 64 == 0):
        raise ValueError("Use complete expert tiles")
    x = (
        weights.view(-1, 4, 4, 2)
        .transpose(1, 2)
        .contiguous()
        .view(-1, 4, 8)
        .float()
        .numpy()
    )
    if not np.isfinite(x).all() or (abs(x) > 8.0).any():
        raise ValueError("Invalid BF16 weight")
    negative = (x < 0) * 8
    x = np.abs(x)
    best = np.full(len(x), np.inf, dtype=np.float32)
    out = np.zeros((len(x), 4), np.uint32)
    for scale, st in enumerate(S):
        lut = (
            (torch.tensor(G, dtype=torch.float32) * (st / 65536))
            .bfloat16()
            .float()
            .numpy()
        )

        def nearest(keys, grid):
            d = np.square(x[..., None] - np.asarray(grid, dtype=np.float32))
            pos = np.argmin(d, axis=-1)
            return np.take_along_axis(d, pos[..., None], axis=-1)[..., 0], np.array(
                keys
            )[pos] ^ negative

        a, i = nearest([0, 2, 4, 6, 9, 11, 13, 15], list(lut[::2]) + list(-lut[1::2]))
        b, j = nearest([1, 3, 5, 7, 8, 10, 12, 14], list(lut[1::2]) + list(-lut[::2]))
        q = np.where(a <= b, i, j)
        fix = i ^ j
        delta = np.abs(a - b)
        adjusted = np.argmin(delta, axis=2)
        wrong = (np.sum(q ^ (q >> 3), axis=2) ^ (scale >> np.arange(4))) & 1
        mask = (np.arange(8) == adjusted[..., None]) & wrong[..., None].astype(bool)
        q = q ^ np.where(mask, fix, 0)
        score = np.minimum(a, b).cumsum(axis=2)[:, :, -1] + np.where(
            wrong, delta.min(axis=2), 0
        )
        score = score.cumsum(axis=1)[:, -1]
        selected = score < best
        best = np.minimum(score, best)
        word = np.sum((q & 7) << (np.arange(8) * 4), axis=2) | np.sum(
            (q & 8) << np.array([0, 16, 4, 20, 8, 24, 12, 28]), axis=2
        )
        out[selected] = word[selected]
    return (
        torch.from_numpy(out.view(np.int32))
        .view(e, m // 16, 2, 8, k // 64, 2, 4)
        .permute(0, 1, 4, 3, 6, 5, 2)
        .reshape(e, m // 16, k // 64, 32, 4)
    )


def mxfp4(x, midmax=True):
    # Normal-range positive magnitudes only, restoring the sign at the end.
    a = x.float().abs().view(-1, 32)
    mx = a.max(1).values
    s = torch.ldexp(torch.ones_like(mx), torch.frexp(mx).exponent - 3)
    s = torch.where(mx >= s * 7, 2 * s, s) if midmax else s
    y = a / s[:, None]
    t = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], device=x.device)
    q = torch.bucketize(y.contiguous(), t)
    q = q + ((q % 2 == 1) & (q < 7) & (y == t[torch.clamp(q, 0, 6)])).long()
    z = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=x.device)[q]
    return (z * s[:, None]).view_as(x).copysign_(x)
