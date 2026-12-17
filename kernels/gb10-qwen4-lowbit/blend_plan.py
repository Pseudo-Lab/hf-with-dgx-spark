"""Set projection widths from the checkpoint alone with a whole-model byte ceiling."""

import budgets

LIMIT = budgets.PARAMETERS // 2
SCALE = 10**12
# 35 persistent int64 values and the two fixed 16 x 8 BF16 lookup layouts.
PERSISTENT = 280
TABLES = 512
BASE = budgets.storage([(3, 3)] * 40, 128, True, 3, "hybrid", trellis=True)
NON_EXPERT = (
    BASE["model_bytes"] - BASE["expert_codes_bytes"] - BASE["expert_metadata_bytes"]
)


def matrix_bytes(side, bits):
    if (
        type(side) is not int
        or side not in (0, 1)
        or type(bits) is not int
        or bits not in (3, 4)
    ):
        raise ValueError("Use a gate/up or down matrix in cyclic W3 or P4")
    n = budgets.UNIT * (2 - side)
    if bits == 4:
        return n // 2
    # 3 code bits, one FP16 scale per 128 weights, one FP16 scale per
    # input channel per expert, plus the matrix's 1,024 pair dictionary.
    return n * 3 // 8 + n // 64 + 2 * 256 * (2048, 512)[side] + 4096


def _pair(i):
    return [3 + (i >> 1), 3 + (i & 1)]


def widths(mask):
    if (
        type(mask) not in (list, tuple)
        or len(mask) != 40
        or any(type(x) is not int or x not in range(4) for x in mask)
    ):
        raise ValueError("Use one 0..3 selection per decoder layer")
    return [_pair(i) for i in mask]


def footprint(mask):
    sizes = [matrix_bytes(j, b) for pair in widths(mask) for j, b in enumerate(pair)]
    experts = sum(sizes)
    total = NON_EXPERT + experts + PERSISTENT
    fixed = TABLES if any(mask) else 0
    return {
        "matrix_bytes": sizes,
        "experts": experts,
        "model_bytes": total,
        "constant_bytes": fixed,
        "resident_bytes": total + fixed,
        "expert_bpw": 8 * (experts + fixed) / budgets.EXPERTS,
        "model_bpw": 8 * (total + fixed) / budgets.PARAMETERS,
    }


def frontier(scores):
    """Exact byte costs. Code books and channel counts differ by projection."""
    states = {0: (0, ())}
    costs = [sum(matrix_bytes(j, b) for j, b in enumerate(_pair(i))) for i in range(4)]
    for layer in scores:
        if len(layer) != 4 or any(type(x) is not int or x < 0 for x in layer):
            raise ValueError("Expected four integer distortions per layer")
        new = {}
        for used, (loss, mask) in states.items():
            for i, delta in enumerate(layer):
                value = (loss + delta, (*mask, i))
                cost = used + costs[i]
                if cost not in new or value < new[cost]:
                    new[cost] = value
        states = new
    return states


def select(scores, limit=LIMIT):
    if len(scores) != 40 or type(limit) is not int:
        raise ValueError("Expected 40 decoder layers and a byte ceiling")
    # Prefer a smaller file on an exact tie. Never subtract the fixed
    # non-expert overhead from the capacity a second time.
    feasible = [
        (loss, cost, mask)
        for cost, (loss, mask) in frontier(scores).items()
        if cost + NON_EXPERT + PERSISTENT + (TABLES if any(mask) else 0) <= limit
    ]
    if not feasible:
        raise ValueError("Below the smallest W3 model")
    return list(min(feasible)[2])


def plans(scores):
    # A fixed five-layer W3 control. At four layers it exceeds the limit.
    fixed = [0 if i % 8 == 4 else 3 for i in range(40)]
    joint = select(scores)
    return {
        name: {
            "mask": mask,
            "distortion": sum(r[m] for r, m in zip(scores, mask, strict=True)),
            **footprint(mask),
        }
        for name, mask in (("blend4", joint), ("spread4", fixed))
    }


# Aggregate losses at 1e-8 resolution. Keep the largest 1/128 per expert
# and projection for the objective, weighted by values per row.
COSINE_SCALE = 10**8
TAIL = 128
CUTS = (2_000_000, 1_000_000, 500_000)
SUM_FIELDS = (
    "rows",
    "zero_source",
    "zero_target",
    "total",
    "tail",
    "loss",
    "below98",
    "below99",
    "below995",
)


def direction_loss(original, decoded):
    """Quantized angular discrepancy, with a specified zero-vector convention."""
    import torch

    if (
        original.shape != decoded.shape
        or original.ndim != 3
        or original.device != decoded.device
    ):
        raise ValueError("Expected paired expert output rows")
    ref = original.double()
    got = decoded.double()
    norm_x = (ref * ref).sum(-1)
    norm_y = (got * got).sum(-1)
    dot = (ref * got).sum(-1)
    denom = (norm_x * norm_y).sqrt()
    cos = torch.where(denom == 0, (norm_x == norm_y).double(), dot / denom)
    values = ((1 - cos).clamp(0, 2) * COSINE_SCALE).round().long()
    return values, norm_x == 0, norm_y == 0


def row_score(original, decoded):
    """One GPU reduction per slab, each row an independent output channel."""
    import torch

    if (
        original.ndim != 3
        or original.size(1) % TAIL
        or not original.size(1)
        or not len(original)
    ):
        raise ValueError("Need equal 1/128 tails")
    parts = []
    for i in range(0, len(original), 8):
        d, x, y = direction_loss(original[i : i + 8], decoded[i : i + 8])
        tail = d.topk(d.shape[1] // TAIL, dim=1, sorted=False).values
        parts.append(
            torch.stack(
                (
                    x.sum(),
                    y.sum(),
                    d.sum(),
                    tail.sum(),
                    *((d > t).sum() for t in CUTS),
                    d.max(),
                )
            )
        )
    totals = torch.stack(parts)
    a, b, t, z, h, j, k, m = torch.cat(
        [totals[:, :-1].sum(0), totals[:, -1].amax().view(1)]
    ).tolist()
    return {
        "rows": original.shape[0] * original.shape[1],
        "zero_source": a,
        "zero_target": b,
        "total": t,
        "tail": z,
        "loss": z * original.size(2),
        "below98": h,
        "below99": j,
        "below995": k,
        "worst": m,
    }


def validate_rows(r, side):
    n = 256 * (1024, 2048)[side]
    width = (2048, 512)[side]
    if (
        set(r) != {*SUM_FIELDS, "worst"}
        or not all(type(x) is int and x >= 0 for x in r.values())
        or r["rows"] != n
        or max(r["zero_source"], r["zero_target"]) > n
        or not 0 <= r["below98"] <= r["below99"] <= r["below995"] <= n
        or not r["worst"] <= 2 * COSINE_SCALE
        or not r["worst"] <= r["tail"] <= r["total"] <= r["tail"] * TAIL
        or r["tail"] > n // TAIL * r["worst"]
        or r["tail"] * width != r["loss"]
    ):
        raise ValueError("Inconsistent output-channel losses")
    for k, t in zip(("below98", "below99", "below995"), CUTS, strict=True):
        if (
            bool(r[k]) != (r["worst"] > t)
            or r[k] * (t + 1) > r["total"]
            or r["total"] > r[k] * r["worst"] + (n - r[k]) * t
        ):
            raise ValueError("Inconsistent channel counts")


def channel_summary(rows, mask):
    seq = [
        entry["channels"][s][b - 3]
        for entry, pair in zip(rows, widths(mask), strict=True)
        for s, b in enumerate(pair)
    ]
    totals = {name: sum(x[name] for x in seq) for name in SUM_FIELDS}
    worst = max(x["worst"] for x in seq)
    n = totals["rows"]
    return dict(
        **totals,
        worst=worst,
        mean_cosine=1 - totals["total"] / (n * COSINE_SCALE),
        minimum_cosine=1 - worst / COSINE_SCALE,
        tail_cosine=1 - totals["loss"] * TAIL / (budgets.EXPERTS * COSINE_SCALE),
    )


def channel_plans(rows):
    scores = []
    for row in rows:
        pairs = row["channels"]
        if len(pairs) != 2 or any(len(p) != 2 for p in pairs):
            raise ValueError("Missing W3/P4 channel pair")
        for side, pair in enumerate(pairs):
            for r in pair:
                validate_rows(r, side)
            if pair[0]["zero_source"] != pair[1]["zero_source"]:
                raise ValueError("Different zero norm source count")
        scores.append(
            [pairs[0][i // 2]["loss"] + pairs[1][i % 2]["loss"] for i in range(4)]
        )
    mask = select(scores)
    return {
        "channel4": {
            "mask": mask,
            "distortion": sum(x[i] for x, i in zip(scores, mask, strict=True)),
            **footprint(mask),
        }
    }
