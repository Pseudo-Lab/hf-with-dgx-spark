"""Paired calibration-free quantization comparisons, using published records only."""

import argparse
import json
import math
import random
from collections import Counter
from pathlib import Path
from statistics import median

import budgets
import evidence as ev
import footprint
import plans
import summarize

HERE = ev.OUT.parent
# Predefined contrasts. A changed assignment, even under the same bit ceiling,
# is a joint comparison. The coupled and trellis runs keep all nominal widths.
CONTRASTS = (
    ("compact-fast", "hybrid"),
    ("hybrid", "channel-4"),
    ("channel-3", "channel-4"),
    ("channel-4", "coupled-4"),
    ("channel-3", "coupled-3"),
    ("channel-3", "trellis-3"),
    ("channel-4", "trellis-4"),
    ("trellis-3", "trellis-fit3"),
    ("channel-3", "trellis-fit3"),
    ("trellis-fit3", "trellis-small"),
    ("compact-fast", "trellis-mid"),
    ("channel-4", "channel-int8"),
    ("channel-4", "channel-ple4"),
    ("channel-4", "channel-fast"),
    ("compact-fast", "channel-3"),
    ("compact-fast", "channel-4"),
    ("rtn3", "w3"),
    *((prior, signed) for signed, prior in plans.SIGNED.items()),
    *((prior, cyclic) for cyclic, prior in plans.CYCLIC.items()),
    *((prior, refined) for refined, prior in plans.RING.items()),
    ("ring-mid", "parity-h16"),
    ("channel-4", "parity-h16"),
    ("hybrid", "parity-h16"),
)
REPEATS = 4096
WINDOW = 8
SEED = 74119


def aggregate(samples, indices):
    n = 0
    change = 0.0
    for i in indices:
        total, diff = samples[i]
        n += total
        change += diff
    return math.expm1(change / n)


def loss_change(original, modified, *, repeats=REPEATS, window=WINDOW, offset=0):
    """Resample contiguous blocks in common, including a partial last block."""
    samples = []
    for i, (left, right) in enumerate(zip(original, modified, strict=True)):
        ev.check(
            left["block"] == right["block"] == i + offset
            and left["targets"] == right["targets"] > 0,
            "Wiki alignment",
        )
        delta = right["nll_sum"] - left["nll_sum"]
        ev.check(math.isfinite(delta), "Nonfinite NLL change")
        samples.append((left["targets"], delta))
    n = len(samples)
    ev.check(1 <= window <= n and repeats > 0, "Invalid resampling setup")
    draw = random.Random(SEED)
    res = []
    for _ in range(repeats):
        indices = []
        for _ in range(0, n, window):
            first = draw.randrange(n)
            indices.extend((first + i) % n for i in range(window))
        res.append(aggregate(samples, indices[:n]))
    res.sort()
    return {
        "ppl_relative_change": aggregate(samples, range(n)),
        "block_resample_quantiles": [
            res[math.floor(0.025 * repeats)],
            median(res),
            res[math.ceil(0.975 * repeats) - 1],
        ],
        "lower_nll_blocks": sum(d < 0 for _, d in samples),
        "higher_nll_blocks": sum(d > 0 for _, d in samples),
        "blocks": n,
    }


def subsets(left, right):
    """Contrast a fixed development prefix and the remaining aligned blocks."""
    ev.check(len(left) == len(right) == 146, "Unexpected Wiki split")
    output = {}
    for key, start, end in (("development", 0, 32), ("remaining", 32, 146)):
        a = left[start:end]
        b = right[start:end]
        result = loss_change(a, b, offset=start)
        n = sum(r["targets"] for r in a)
        ev.check(
            n == (65504 if not start else 231543), "Unexpected number of positions"
        )
        result.update(
            first_block=start,
            targets=n,
            base_ppl=math.exp(sum(r["nll_sum"] for r in a) / n),
            candidate_ppl=math.exp(sum(r["nll_sum"] for r in b) / n),
        )
        output[key] = result
    return output


def compare(old, new, answers, after):
    prior = old["quality"]
    candidate = new["quality"]
    for k in ("kmmlu", "checks"):
        ev.check(
            [r["ids_sha256"] for r in prior[k]]
            == [r["ids_sha256"] for r in candidate[k]],
            "Unpaired sample",
        )
    changed = sum(
        a != b
        for a, b in zip(old["options"]["bits"], new["options"]["bits"], strict=True)
    )
    exact_assignment = (
        new["profile"] in plans.COUPLED
        and plans.COUPLED[new["profile"]] == old["profile"]
    )
    residual = (old["profile"], new["profile"]) == ("ring-mid", "parity-h16")
    if residual:
        ev.check(
            changed == 0
            and dict(old["options"], sign_code="h16") == new["options"]
            and new["storage"] == budgets.parity_storage(3, 0, 120)
            and new["model_bytes"] - old["model_bytes"] == 12 * budgets.EXPERTS // 128,
            "Changed parity control",
        )
    pairs_control = (old["profile"], new["profile"]) == ("ring-mid", "refit-w3")
    if pairs_control:
        ev.check(
            changed == 0
            and dict(old["options"], fit_pairs=True) == new["options"]
            and old["storage"] == new["storage"]
            and old["model_bytes"] == new["model_bytes"],
            "Changed W3 refinement control",
        )
    polish_control = (old["profile"], new["profile"]) == ("parity-h16", "polish-h16")
    if polish_control:
        ev.check(
            changed == 0
            and dict(old["options"], polish=True) == new["options"]
            and old["storage"] == new["storage"] == budgets.parity_storage(3, 0, 120)
            and old["model_bytes"] == new["model_bytes"],
            "Changed H16 refinement control",
        )
    ring_control = plans.RING.get(new["profile"]) == old["profile"]
    if ring_control:
        ev.check(
            changed == 0
            and old["options"]["signed_scales"] is True
            and old["options"]["cyclic"] is True
            and old["options"]["group"] == 128
            and dict(old["options"], closed_search=True) == new["options"]
            and old["storage"] == new["storage"]
            and old["model_bytes"] == new["model_bytes"],
            "Changed closed-search control",
        )
    cyclic_control = plans.CYCLIC.get(new["profile"]) == old["profile"]
    if cyclic_control:
        ev.check(
            changed == 0
            and old["options"]["signed_scales"] is True
            and dict(old["options"], cyclic=True) == new["options"]
            and old["storage"] == new["storage"]
            and old["model_bytes"] == new["model_bytes"],
            "Changed cyclic control",
        )
    signed_control = plans.SIGNED.get(new["profile"]) == old["profile"]
    if signed_control:
        ev.check(
            changed == 0
            and old["options"]["trellis"] is True
            and dict(old["options"], signed_scales=True) == new["options"]
            and old["storage"] == new["storage"]
            and old["model_bytes"] == new["model_bytes"],
            "Changed signed-scale control",
        )
    trellis_control = plans.TRELLIS.get(new["profile"]) == old["profile"]
    if trellis_control:
        ev.check(
            changed == 0
            and dict(old["options"], trellis=True) == new["options"]
            and old["storage"]["expert_codes_bytes"]
            == new["storage"]["expert_codes_bytes"]
            and old["storage"]["packed_linear_bytes"]
            == new["storage"]["packed_linear_bytes"],
            "Changed trellis control",
        )
    if exact_assignment:
        ev.check(
            changed == 0
            and dict(old["options"], coupled=True) == new["options"]
            and old["storage"] == new["storage"],
            "Changed fixed grid",
        )
    result = {
        "same_widths_control": exact_assignment
        or trellis_control
        or signed_control
        or cyclic_control
        or ring_control
        or residual
        or pairs_control
        or polish_control,
        "changed_layer_pairs": changed,
        "model_bytes_delta": new["model_bytes"] - old["model_bytes"],
        "first_token": ev.transitions(prior["kmmlu"], candidate["kmmlu"]),
        "restricted": ev.transitions(
            prior["kmmlu"], candidate["kmmlu"], "choice_correct"
        ),
        "json": ev.transitions(prior["checks"], candidate["checks"]),
        "wiki": loss_change(old["wiki"]["blocks"], new["wiki"]["blocks"]),
    }
    codecs = (
        plans.TRELLIS.keys()
        | plans.WIDE.keys()
        | plans.SIGNED.keys()
        | plans.CYCLIC.keys()
        | plans.RING.keys()
        | plans.CORRECTION.keys()
    )
    if old["profile"] in codecs or new["profile"] in codecs:
        result["subsets"] = subsets(old["wiki"]["blocks"], new["wiki"]["blocks"])
    if answers and after:
        ev.check(
            [(r["subject"], r["row"]) for r in answers]
            == [(r["subject"], r["row"]) for r in after],
            "Answer alignment",
        )
        result["leading"] = ev.transitions(answers, after)
        result["leading"].update(
            original_correct=sum(r["correct"] for r in answers),
            same_letter=sum(
                a["letter"] == b["letter"] for a, b in zip(answers, after, strict=True)
            ),
            same_ids=sum(
                a["output"] == b["output"] for a, b in zip(answers, after, strict=True)
            ),
        )
    return result


def layout(name, source, stats):
    size = source["model_bytes"] - 280
    weights = source["storage"]
    ev.check(
        size == weights["model_bytes"] and size > 2 * footprint.VISION, "Storage size"
    )
    text_bytes = size - 2 * footprint.VISION
    plan = source["options"]["bits"]
    if type(plan) is int:
        plan = [[plan, plan] for _ in range(40)]
    out = {
        "profile": name,
        "layer_counts": dict(sorted(Counter(str(a) + str(b) for a, b in plan).items())),
        "model_bytes": size,
        "model_bpw": 8 * size / budgets.PARAMETERS,
        "text_bytes": text_bytes,
        "text_bpw": 8 * text_bytes / footprint.TEXT,
        "expert_bpw": weights["expert_bpw"],
        "ple_bpw": 8 * weights["ple_bytes"] / budgets.PLE,
        "dense": source["options"]["dense"],
        "quality": stats["quality"],
        "wiki": stats["wiki"],
        "peak_gib": stats["peak_gib"],
        "tps": [stats["timing"][k]["128"]["decode_tok_s"]["median"] for k in ev.CASES],
        "first_difference": [
            stats["vs_original"][k]["first_difference"] for k in ev.CASES
        ],
    }
    if name in plans.CORRECTION:
        resident = size + weights.get("shared_bytes", 0)
        out.update(
            resident_model_bytes=resident,
            resident_model_bpw=8 * resident / budgets.PARAMETERS,
            resident_text_bpw=8 * (resident - 2 * footprint.VISION) / footprint.TEXT,
            resident_expert_bpw=weights.get(
                "resident_expert_bpw", weights["expert_bpw"]
            ),
        )
        ev.check(
            max(
                out[k]
                for k in (
                    "resident_model_bpw",
                    "resident_text_bpw",
                    "resident_expert_bpw",
                )
            )
            <= 4,
            "Exceeded parity ceiling",
        )
    cycle = plans.RING.get(name, name)
    parent = plans.CYCLIC.get(cycle, cycle)
    baseline = plans.SIGNED.get(parent, parent)
    control = (plans.COUPLED | plans.TRELLIS).get(baseline, baseline)
    if control == "trellis-fit3":
        control = "channel-3"
    if control in plans.CHANNEL:
        limit = plans.CHANNEL[control][1]
        ev.check(
            max(out[k] for k in ("model_bpw", "text_bpw", "expert_bpw")) <= limit,
            "Exceeded declared ceiling",
        )
    return out


def collect(folder, git):
    stats = summarize.collect(folder, git=git)
    inputs = {
        name: ev.read(folder / (name + ".json"))
        for name in stats
        if name not in ev.EXACT
    }
    answers = {
        name: ev.read(folder / (name + "-answers.json"))["answers"]
        for name in inputs
        if "leading" in stats[name]["quality"]
    }
    controls = {}
    for a, b in CONTRASTS:
        if a in inputs and b in inputs:
            controls[f"{a}/{b}"] = compare(
                inputs[a], inputs[b], answers.get(a), answers.get(b)
            )
    return {
        "resampling": {"repeats": REPEATS, "window": WINDOW, "seed": SEED},
        "models": {k: layout(k, x, stats[k]) for k, x in inputs.items()},
        "contrasts": controls,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--records", type=Path, default=ev.OUT)
    p.add_argument("--output", type=Path, default=HERE / "quantization.json")
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    result = collect(args.records, args.git)
    if args.write:
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    ev.check(ev.read(args.output) == result, "Recompute the paired report")
    for name, r in result["models"].items():
        print(
            name,
            round(r["model_bpw"], 4),
            round(r["text_bpw"], 4),
            round(r["wiki"]["ppl"], 5),
            r["quality"].get("leading", {}).get("correct"),
        )
