"""Plan a weight-only W3/P4 mixture within Channel4's exact byte ceiling."""

from decimal import Decimal, localcontext
from functools import cache

import blend_plan as budget

LIMIT = 27_743_878_904
VAR_SCALE = 10**12
ALPHA_SCALE = 10**7
TILE = 256
TAILS = (5, 10, 20)
COUNT = 16 * TILE
PRIMARY = "tail10"
SETTINGS = {
    "tile": TILE,
    "tails": list(TAILS),
    "k": [COUNT * t // 100 for t in TAILS],
    "eigenvalues": COUNT,
    "variance_scale": VAR_SCALE,
    "alpha_scale": ALPHA_SCALE,
    "budget": LIMIT,
    "primary": PRIMARY,
}


def measure(group):
    """One projection is 512 x 2048, transposed for down. Pool 16 spectra."""
    import numpy as np

    if group.dtype != np.uint16 or group.shape not in ((512, 2048), (2048, 512)):
        raise ValueError("Expected one raw BF16 projection")
    w = (group.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    h, k = w.shape
    blocks = w.reshape(h // TILE, TILE, k // TILE, TILE).transpose(0, 2, 1, 3)
    blocks = np.ascontiguousarray(blocks.reshape(-1, TILE, TILE))
    eigen = np.linalg.eigvalsh(blocks @ blocks.transpose(0, 2, 1)).ravel()
    return [round(float(w.var()) * VAR_SCALE), *hill(eigen)]


def hill(eigen):
    import numpy as np

    values = np.sort(eigen)
    if values.shape != (COUNT,) or not np.isfinite(values).all():
        raise ValueError("Bad projection spectrum")
    result = []
    for k in SETTINGS["k"]:
        base = values[-k - 1]
        if base <= 0 or values[-1] <= base:
            raise ValueError("No positive spectral tail")
        estimate = 1 + k / np.log(values[-k:] / base).sum()
        result.append(round(float(estimate) * ALPHA_SCALE))
    return result


def validate(layers):
    if len(layers) != 40:
        raise ValueError("Expected every layer")
    for layer in layers:
        if len(layer) != 256:
            raise ValueError("Expected all experts")
        for expert in layer:
            if len(expert) != 3:
                raise ValueError("Expected gate, up and down")
            for group in expert:
                if not (
                    len(group) == 4
                    and all(type(v) is int for v in group)
                    and 0 < group[0] < VAR_SCALE
                    and all(ALPHA_SCALE < a < 1000 * ALPHA_SCALE for a in group[1:])
                ):
                    raise ValueError("Invalid variance or tail statistic")


def scores(layers, column):
    """Use exact population moments and deterministic integer knapsack costs.

    Max(alpha) replaces median(alpha) in a common multiplicative factor.
    This keeps the smallest multiplier at one before integer rounding.
    The common 1/256 for four-bit weights cancels. Every projection has
    the same number of parameters. The 3-bit cost is four times as large.
    """
    if column not in range(4):
        raise ValueError("Unknown spectral tail")
    with localcontext() as ctx:
        ctx.prec = 32
        gamma = Decimal(0)
        largest = 1
        if column:
            alphas = [
                group[column]
                for layer in layers
                for expert in layer
                for group in expert
            ]
            n = len(alphas)
            spread = n * sum(v * v for v in alphas) - sum(alphas) ** 2
            if not spread:
                raise ValueError("Constant importance proxy")
            lo, largest = min(alphas), max(alphas)
            gamma = Decimal(lo * (largest - lo) * n * n) / spread
            if gamma > 10000:
                raise ValueError("Degenerate importance distribution")

        @cache
        def coefficient(a):
            return (Decimal(largest) / a) ** gamma if column else Decimal(1)

        rows = []
        for layer in layers:
            one = [0, 0, 0]
            for expert in layer:
                for j, group in enumerate(expert):
                    one[j] += round(group[0] * coefficient(group[column]))
            # The kernel uses a common width across 256 experts of a
            # projection and jointly packs the gate and up matrices.
            rows.append(
                [
                    (one[0] + one[1]) * (4 if i < 2 else 1)
                    + one[2] * (4 if i % 2 == 0 else 1)
                    for i in range(4)
                ]
            )
        return rows, float(gamma)


def schedule(layers, *, limit=LIMIT):
    validate(layers)
    results = {}
    for col, label in enumerate(("variance", *(f"tail{t}" for t in TAILS))):
        rows, gamma = scores(layers, col)
        mask = budget.select(rows, limit)
        cost = budget.footprint(mask)
        results[label] = {
            "gamma": gamma,
            "mask": mask,
            "resident_bytes": cost["resident_bytes"],
            "loss": sum(r[k] for r, k in zip(rows, mask, strict=True)),
        }
    return results
