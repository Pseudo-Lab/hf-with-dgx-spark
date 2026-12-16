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
    if dense in ("hybrid", "int8", "recurrent", "mixer"):
        # INT8 uses one 16-bit step per 128 weights. Compute the exact
        # replaced groups as differences of nested projection sets.
        choices = {
            "hybrid": (1, 2, 3),
            "int8": (0, 1, 2, 3),
            "recurrent": (1,),
            "mixer": (3,),
        }
        levels = [linear_budget(k) for k in (None, "head", "delta", "all", "extended")]
        total, cost = levels[-1]
        for i in choices[dense]:
            n, b = levels[i]
            nn, bb = levels[i + 1]
            cost += (nn - n) * 8 + (nn - n) // 128 * 16 - (bb - b)
        return total, cost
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


def storage(plan, group, compact, ple, dense=None, *, trellis=False):
    """Bits including affine metadata, one column scale, and the PLE table grid."""
    codes = sum(2 * a + b for a, b in plan) * UNIT
    overhead = EXPERTS // group * (16 if compact else 32) + COLUMNS * 16
    if compact:
        overhead += OUTPUT_ROWS * 32
    table = PLE * 16 if ple is None else PLE * ple + ROWS * 16 + (1 << ple) * 32
    if trellis:
        if not compact or ple not in (2, 3) or group not in (64, 128):
            raise ValueError("Invalid trellis metadata budget")
        # One FP16 RMS per group replaces the two 8-bit fields.
        # A fixed pair book per matrix replaces two FP16 units per row.
        for pair in plan:
            for width, rows in zip(pair, (256 * 1024, 256 * 2048), strict=True):
                if width in (2, 3):
                    overhead += (16 << (2 * width)) * 32 - rows * 32
                elif width != 4:
                    raise ValueError("Invalid trellis width")
        table += (16 << ple) * 16 - (1 << ple) * 32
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


def parity_storage(bits, e4, h16):
    """Count uniform cyclic experts and shared side tables for the model including vision.

    Units are 256 x 512 x 2048 values. One gate/up costs two units and
    one down costs one. model_bytes counts weight tensors as in storage().
    Also count the shared lookup tables once for capacity decisions.
    """
    if (
        type(bits) is not int
        or bits not in (2, 3)
        or any(type(n) is not int or n < 0 for n in (e4, h16))
        or e4 + h16 > 120
    ):
        raise ValueError("Invalid parity storage request")
    data = storage([[bits, bits]] * 40, 128, True, bits, "hybrid", trellis=True)
    constant = (4096 if h16 else 0) + (64 if e4 + h16 else 0)
    residual = UNIT // 128 * (13 * e4 + 12 * h16)
    data["model_bytes"] += residual
    data["expert_metadata_bytes"] += residual
    data["expert_bpw"] = (
        8 * (data["expert_codes_bytes"] + data["expert_metadata_bytes"]) / EXPERTS
    )
    data["model_bpw"] = 8 * data["model_bytes"] / PARAMETERS
    return dict(
        data,
        residual_bytes=residual,
        shared_bytes=constant,
        resident_expert_bpw=data["expert_bpw"] + 8 * constant / EXPERTS,
        resident_model_bytes=data["model_bytes"] + constant,
        resident_model_bpw=8 * (data["model_bytes"] + constant) / PARAMETERS,
    )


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


def joint(records, ple, dense, ceiling, *, trellis128=False):
    """Choose an ordered pair of widths for every layer at fixed byte cost.

    The cost for the two matrices is coupled by the local gate/up/down
    surrogate. Separately ranking 80 individual improvements loses that term.
    """
    if len(records) != 40 or ceiling not in (3, 4):
        raise ValueError("Expected 40 layers and a three- or four-bit budget")
    low = ceiling - 1
    if trellis128 and (ceiling, ple, dense) != (3, 2, "hybrid"):
        raise ValueError("Use the PLE2 three-bit plan with 128-column trellis groups")
    group = 128 if trellis128 else 64
    base = storage([[low, low]] * 40, group, True, ple, dense, trellis=trellis128)
    capacity = (
        min(
            ceiling * PARAMETERS - 8 * base["model_bytes"],
            ceiling * EXPERTS
            - 8 * (base["expert_codes_bytes"] + base["expert_metadata_bytes"]),
        )
        // UNIT
    )
    if trellis128:
        # Three-bit books cost slightly more per matrix. Bound all book
        # assignments with the two extreme inventories. The integer floor
        # must be identical, before solving in units of 256*512*2048 bits.
        full = storage([[3, 3]] * 40, group, True, ple, dense, trellis=True)
        min_cap = (
            120
            + min(
                3 * PARAMETERS - 8 * full["model_bytes"],
                3 * EXPERTS
                - 8 * (full["expert_codes_bytes"] + full["expert_metadata_bytes"]),
            )
            // UNIT
        )
        if capacity != min_cap:
            raise ValueError("Codebook cost can change the integer budget")
    if not 0 <= capacity <= 120:
        raise ValueError("Invalid layer budget")
    states = {0: (0.0, ())}
    for index, row in enumerate(records):
        if row["layer"] != index:
            raise ValueError("Layer indices changed")
        after = {}
        for a in (low, ceiling):
            for b in (low, ceiling):
                loss = row["pairs"][str(a) + str(b)]
                if not isfinite(loss) or loss < 0:
                    raise ValueError("Invalid channel cost")
                cost = 2 * (a - low) + (b - low)
                for used, (prior, path) in states.items():
                    amount = used + cost
                    candidate = (prior + loss, path + ((a, b),))
                    if amount <= capacity and (
                        amount not in after or candidate < after[amount]
                    ):
                        after[amount] = candidate
        states = after
    value, path = min(states.values())
    plan = [list(pair) for pair in path]
    storage_cost = storage(plan, group, True, ple, dense, trellis=trellis128)
    if max(storage_cost["model_bpw"], storage_cost["expert_bpw"]) > ceiling:
        raise ValueError("Exceeded bit cap")
    return {
        "plan": plan,
        "capacity": capacity,
        "proxy_error": value,
        "storage": storage_cost,
    }
