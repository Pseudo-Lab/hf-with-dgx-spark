"""Compute exact storage and choose widths using only weight statistics."""

from math import isfinite

PARAMETERS = 55_964_637_040
ROWS = 160_003_584
PLE = ROWS * 128
UNIT = 256 * 512 * 2048
EXPERTS = 120 * UNIT
OTHER = PARAMETERS - PLE - EXPERTS
COLUMNS = 40 * 256 * (2048 + 512)
OUTPUT_ROWS = 40 * 256 * (1024 + 2048)


def linear_budget(dense):
    # (count, row tiles, tile rows, input columns). 32-wide groups store
    # FP16 step and intercept, plus one FP16 factor per tile input column.
    shapes = []
    if dense in ("head", "delta", "all", "extended"):
        shapes.append((1, 97, 2560, 2048))
    if dense in ("delta", "all", "extended"):
        shapes += [(30, 4, 2048, 2048), (30, 2, 2048, 2048), (30, 1, 2048, 4096)]
    if dense in ("all", "extended"):
        shapes += [(10, 4, 2048, 2048), (10, 1, 2048, 4096)]
    if dense == "extended":
        shapes += [(81, 1, 256, 8192), (81, 1, 8192, 256)]
    if dense not in (None, "head", "delta", "all", "extended"):
        raise ValueError("Unknown linear budget")
    elements = sum(t * n * m * k for t, n, m, k in shapes)
    return elements, elements * 5 + sum(t * n * k * 16 for t, n, _, k in shapes)


def storage(plan, group, compact, ple, dense=None):
    """Bits including affine metadata, one column scale, and the PLE table grid."""
    codes = sum(2 * a + b for a, b in plan) * UNIT
    overhead = EXPERTS // group * (16 if compact else 32) + COLUMNS * 16
    if compact:
        overhead += OUTPUT_ROWS * 32
    table = PLE * 16 if ple is None else PLE * ple + ROWS * 16 + (1 << ple) * 32
    linear, packed = linear_budget(dense)
    total = codes + overhead + table + packed + (OTHER - linear) * 16
    return {
        "expert_codes_bytes": codes // 8,
        "expert_metadata_bytes": overhead // 8,
        "ple_bytes": table // 8,
        "packed_linear_bytes": packed // 8,
        "other_bytes": (OTHER - linear) * 2,
        "model_bytes": total // 8,
        "expert_bpw": (codes + overhead) / EXPERTS,
        "model_bpw": total / PARAMETERS,
    }


def allocate(scores, capacity):
    """Exact 0/1 knapsack. Each gate+up tensor costs twice a down tensor."""
    states = {0: (0.0, ())}
    for i, gain in enumerate(scores):
        if not (isfinite(gain) and gain > 0):
            raise ValueError("Invalid score")
        cost = 2 - i % 2
        after = {}
        for used, (score, bits) in states.items():
            for step in (0, 1):
                next_cost = used + step * cost
                proposal = (score + step * gain, bits + (3 + step,))
                if next_cost <= capacity and (
                    next_cost not in after or proposal > after[next_cost]
                ):
                    after[next_cost] = proposal
        states = after
    return max(states.values())


def mixed(records, compact, ple, dense=None):
    base = storage([[3, 3]] * 40, 64, compact, ple, dense)
    capacity = (
        min(
            4 * EXPERTS
            - 8 * (base["expert_codes_bytes"] + base["expert_metadata_bytes"]),
            4 * PARAMETERS - 8 * base["model_bytes"],
        )
        // UNIT
    )
    if len(records) != 40 or not 0 < capacity < 120:
        raise ValueError("Invalid weight budget")
    scores = []
    for row in records:

        def benefit(name, row=row):
            entry = row[name]
            return (
                entry["weighted_mse"]["compact" if compact else "plain"]["3"]
                - entry["weighted_mse"]["compact" if compact else "plain"]["4"]
            )

        scores.extend([benefit("gate") + benefit("up"), benefit("down")])
    score, widths = allocate(scores, capacity)
    plan = [list(widths[i : i + 2]) for i in range(0, 80, 2)]
    return {
        "plan": plan,
        "capacity": capacity,
        "proxy_gain": score,
        "storage": storage(plan, 64, compact, ple, dense),
    }
