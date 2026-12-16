"""Weight-only plans shared by the GB10 study and CPU record checks."""

import json

import budgets

EXACT = ("bf16-graph", "lossless", "lossless-plus")
# The second member is the overall cap, including scales and zero-points.
CHANNEL = {
    "channel-3": (2, 3, "hybrid"),
    "channel-4": (3, 4, "hybrid"),
    "channel-int8": (3, 4, "int8"),
    "channel-ple4": (4, 4, "mixer"),
    "channel-fast": (3, 4, "extended"),
}
# Use the exact same widths as a control. Refine only down codes.
COUPLED = {
    "coupled-3": "channel-3",
    "coupled-4": "channel-4",
    "coupled-ple4": "channel-ple4",
}
# Fix every layer width to isolate changing the W2/W3 codec and metadata.
TRELLIS = {"trellis-3": "channel-3", "trellis-4": "channel-4"}
# These alternatives change group size and/or widths. They do not belong
# in TRELLIS, which is reserved for exactly matched width assignments.
WIDE = {"trellis-fit3": None, "trellis-small": 2, "trellis-mid": 3}
# RING keeps the CYCLIC on-device format. Only the offline search changes.
RING = {"ring-fit3": "cyclic-fit3"}
CYCLIC = {"cyclic-fit3": "signed-fit3"}
SIGNED = {
    "signed-fit3": "trellis-fit3",
    "signed-small": "trellis-small",
    "signed-4": "trellis-4",
}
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
    "mixer": (True, 3, "mixer"),
    "mixer-ple4": (True, 4, "mixer"),
    "hybrid": (True, 3, "hybrid"),
    "int8": (True, 3, "int8"),
    "recurrent": (True, 3, "recurrent"),
    **{key: (True, ple, dense) for key, (ple, _, dense) in CHANNEL.items()},
}
MIXED.update({name: MIXED[base] for name, base in (COUPLED | TRELLIS).items()})
MIXED.update({name: (True, w or 2, "hybrid") for name, w in WIDE.items()})
MIXED.update({name: MIXED[base] for name, base in SIGNED.items()})
MIXED.update({name: MIXED[base] for name, base in CYCLIC.items()})
MIXED.update({name: MIXED[base] for name, base in RING.items()})
# A uniform cyclic W3 control and the same converted matrix plus 12 bytes
# per 128 weights. They share the entire PLE, dense and channel plan.
CORRECTION = {
    "ring-mid": None,
    "refit-w3": None,
    "parity-h16": "h16",
    "polish-h16": "h16",
}
PARTIAL = {k + "-h16": k for k in ("joint", "even", "matched")}
CORRECTION.update(dict.fromkeys(PARTIAL, "h16"))
MIXED.update({name: MIXED["trellis-mid"] for name in CORRECTION})
UNIFORM = {
    # expert width, group, compact, PLE width
    "rtn3": (3, 128, False, 3),
    "w3": (3, 128, False, 3),
    "compact3": (3, 64, True, 3),
    "w2": (2, 128, True, 2),
    "w2g32": (2, 32, True, 2),
    "w4": (4, 64, False, 4),
}


def allocation(files):
    # The public and private run directories share this relative layout.
    import h16_allocation_check as choice

    folder = files.parent
    scores = json.loads((folder / "h16-allocation" / "weights.json").read_text())
    shards = json.loads((folder / "h16-shards" / "shards.json").read_text())
    choice.audit(scores, shards, git=False)
    return scores


def layout(profile, files):
    if profile in CORRECTION:
        options, budget = layout("trellis-mid", files)
        options.update(signed_scales=True, cyclic=True, closed_search=True)
        if CORRECTION[profile] is not None:
            options.update(sign_code=CORRECTION[profile])
            budget = budgets.parity_storage(3, 0, 120)
        if profile in PARTIAL:
            mask = allocation(files)["plans"][PARTIAL[profile]]
            options.update(h16_mask=mask)
            budget = budgets.parity_storage(3, 0, sum(mask))
        if profile == "refit-w3":
            options.update(fit_pairs=True)
        if profile == "polish-h16":
            options.update(polish=True)
        return options, budget
    if profile in RING:
        options, budget = layout(RING[profile], files)
        return dict(options, closed_search=True), budget
    if profile in CYCLIC:
        options, budget = layout(CYCLIC[profile], files)
        return dict(options, cyclic=True), budget
    if profile in SIGNED:
        options, budget = layout(SIGNED[profile], files)
        return dict(options, signed_scales=True), budget
    if profile in WIDE:
        width = WIDE[profile]
        options, _ = layout("channel-4" if width == 3 else "channel-3", files)
        if width is None:
            # Use only the frozen analytical costs from the weight
            # matrices. No evaluation IDs, activations or labels.
            rows = json.loads((files / "moment-costs.json").read_text())["rows"]
            plan = budgets.joint(rows, 2, "hybrid", 3, trellis128=True)["plan"]
        else:
            plan = [[width, width] for _ in range(40)]
        options.update(bits=plan, group=128, trellis=True)
        return options, budgets.storage(
            plan, 128, True, options["ple_bits"], options["dense"], trellis=True
        )
    if profile in TRELLIS:
        options, _ = layout(TRELLIS[profile], files)
        budget = budgets.storage(
            options["bits"],
            options["group"],
            options["compact"],
            options["ple_bits"],
            options["dense"],
            trellis=True,
        )
        return dict(options, trellis=True), budget
    if profile in COUPLED:
        options, budget = layout(COUPLED[profile], files)
        return dict(options, coupled=True), budget
    if profile in CHANNEL:
        compact, ple, dense = MIXED[profile]
        group = 64
        source = json.loads((files / "moment-costs.json").read_text())
        cap = CHANNEL[profile][1]
        design = budgets.joint(source["rows"], ple, dense, cap)
        if source["layouts"][profile] != design:
            raise ValueError("Channel plan does not match the weights-only record")
        plan = design["plan"]
    elif profile in MIXED:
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
    if profile in CHANNEL:
        options["weighted"] = True
    return options, budgets.storage(plan, group, compact, ple, dense)
