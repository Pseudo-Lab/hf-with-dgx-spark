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
