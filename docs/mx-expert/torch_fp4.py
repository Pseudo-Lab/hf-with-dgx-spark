"""Direct PyTorch FP4 controls. Require identical pre-encoded values."""

import numpy as np
import torch
from torch.nn import functional as F


def blocked(v):
    # One 128 by 4 tile of scale factors, 32 rows of four 4-byte runs.
    m, g = v.shape
    if m % 128 or g % 4:
        raise ValueError("Need complete 128x4 scale tiles")
    return (
        v.reshape(m // 128, 4, 32, g // 4, 4)
        .transpose(0, 3, 2, 1, 4)
        .copy()
        .reshape(-1)
    )


def operand(c, s, mx):
    from driver import require

    m, _ = c.shape
    q = (
        torch.from_numpy((c[:, 0::2] | (c[:, 1::2] << 4)).copy())
        .cuda()
        .view(torch.float4_e2m1fn_x2)
    )
    if mx:
        scale = torch.from_numpy(blocked(s)).cuda().view(torch.float8_e8m0fnu)
        return q, [scale], [F.ScalingType.BlockWise1x32], [F.SwizzleType.SWIZZLE_32_4_4]
    # Rebalance one power of two per matrix to fit lossless exponent
    # spans in E4M3. Zero groups are indifferent to their scale.
    e = s.astype(np.int32) - 127
    active = (c.reshape(m, -1, 32) & 7).any(axis=2)
    lo, hi = e[active].min(), e[active].max()
    if hi - lo > 17:
        raise ValueError("E4M3 span")
    shift = int(hi - 8)
    reduced = np.where(active, e - shift, 0)
    v = np.ldexp(np.ones_like(e, dtype=np.float32), reduced)
    sf = torch.from_numpy(blocked(v.repeat(2, axis=1)))
    sf8 = sf.to(torch.float8_e4m3fn)
    require(torch.equal(sf, sf8.float()), "E4M3 conversion")
    global_scale = torch.tensor([2.0**shift], device="cuda", dtype=torch.float32)
    return (
        q,
        [sf8.cuda(), global_scale],
        [F.ScalingType.BlockWise1x16, F.ScalingType.TensorWise],
        [F.SwizzleType.SWIZZLE_32_4_4, F.SwizzleType.NO_SWIZZLE],
    )


def candidate(a, b, *, mx=False):
    x, sa, ta, wa = operand(*a, mx)
    y, sb, tb, wb = operand(*b, mx)

    def launch():
        return F.scaled_mm(x, y.T, sa, ta, sb, tb, wa, wb, output_dtype=torch.bfloat16)

    return launch
