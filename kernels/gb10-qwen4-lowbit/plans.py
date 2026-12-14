"""Weight-only plans shared by the GB10 study and CPU record checks."""

import json

import budgets

EXACT = ("bf16-graph", "lossless", "lossless-plus")
# Layouts are selected from weights and capacity alone. gamma keeps the
# balanced allocation and quantizes dense paths without reusing freed bits.
MIXED = {
    "balanced": (True, 3, None),
    "experts_first": (False, 2, None),
    "delta": (True, 3, "delta"),
    "head": (True, 3, "head"),
    "fast": (True, 3, "all"),
    "fast_ple4": (True, 4, "all"),
    "gamma": (True, 3, "all"),
    "compact-fast": (True, 3, "extended"),
    "extended": (True, 3, "extended"),
    "extended-ple4": (True, 4, "extended"),
    "plain-fast": (False, 3, "extended"),
}
UNIFORM = {
    # expert width, group, compact, PLE width
    "rtn3": (3, 128, False, 3),
    "w3": (3, 128, False, 3),
    "compact3": (3, 64, True, 3),
    "w2": (2, 128, True, 2),
    "w2g32": (2, 32, True, 2),
    "w4": (4, 64, False, 4),
}


def layout(profile, files):
    if profile in MIXED:
        compact, ple, dense = MIXED[profile]
        group = 64
        scores = json.loads((files / "spectra.json").read_text())
        key = "balanced" if profile in ("gamma", "compact-fast") else profile
        recomputed = budgets.mixed(scores["rows"], *MIXED[key])
        plan = recomputed["plan"]
        if key in scores and recomputed != scores[key]:
            raise ValueError("The recorded mixed plan is inconsistent")
    else:
        bits, group, compact, ple = UNIFORM[profile]
        plan = [[bits, bits] for _ in range(40)]
        dense = None
    it, steps, starts = (0, 0, 1) if profile == "rtn3" else (3, 8, 4)
    options = {
        "bits": plan,
        "ple_bits": ple,
        "dense": dense,
        "compact": compact,
        "group": group,
        "iterations": it,
        "steps": steps,
        "starts": starts,
    }
    return options, budgets.storage(plan, group, compact, ple, dense)
