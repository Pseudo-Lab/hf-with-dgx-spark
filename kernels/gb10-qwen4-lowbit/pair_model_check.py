"""Check both physical layouts, paired quality controls and the active table family."""

import argparse
import json
from pathlib import Path

import budgets
import evidence as ev
import holdout
import lane_model_check as lane
import lane_prompt_check as prompt
import lane_quality_check as panel
import pair_fit_check as fit
import walsh_fit_check as signs
import walsh_grid_check as grid

OUT = lane.OUT.parent / "pair-model"
SOURCES = panel.SOURCES | {
    "pair_fit_check.py",
    "fit_pairs.rs",
    "lane_prompt_check.py",
    "pair_model_run.py",
    "pair_model_check.py",
}


SCHEMES = ("pair", "same", "walsh", "sign128", "walsh128", "cross128")
EXPANDED = ("sign128", "walsh128", "cross128")


def extra(scheme):
    ev.check(scheme in SCHEMES, "Unknown table family")
    if scheme == "cross128":
        return {
            *grid.SOURCES,
            "walsh_fit_check.py",
            "walsh_grid_check.py",
            "extend_fit_check.py",
        }
    return set() if scheme == "pair" else {*signs.SOURCES, "walsh_fit_check.py"}


def item(data, bits, scheme):
    extra(scheme)
    if scheme == "cross128":
        x = data["sets"][str(bits)]
        return {
            "levels": x["trials"][x["winner"]]["levels"],
            "words": x["last"]["words"],
        }
    return data["sets"][(scheme if scheme != "pair" else "") + str(bits)]


def references(root, git, bits, *, scheme="pair"):
    extra(scheme)
    lane.modes(bits)
    scalar_inputs = panel.references(root, git, bits)
    refs, _, controls = scalar_inputs
    comparison = ev.read(root / "lane-quality" / f"panel{bits}.json")
    panel.audit(comparison, scalar_inputs, git, bits)
    controls = {
        **controls,
        "scalar": {
            "verified": comparison["verified"],
            "results": [x["result"] for x in comparison["passes"][0]["answers"]],
        },
    }
    if scheme == "pair":
        data = ev.read(root / "pair-fit/result.json")
        fit.audit(data, refs[4], git=git)
    elif scheme == "cross128":
        data = ev.read(root / "walsh-grid/fit.json")
        grid.audit(data, grid.references(root, git=git), git=git)
        grid.gpu(ev.read(root / "walsh-grid/gpu.json"), data, git=git)
    else:
        expanded = scheme in EXPANDED
        data = ev.read(root / ("sign128-fit" if expanded else "walsh-fit") / "fit.json")
        signs.audit(data, refs[4], git=git, expanded=expanded)
    return (*refs[:4], data, refs[-1]), controls


def size(tag, *, scheme="pair"):
    extra(scheme)
    if scheme in EXPANDED:
        word = lane.word_width(tag, sign128=True)
        return lane.base.widths.FIXED + budgets.EXPERTS * word // 64 + 80 * 2048
    if scheme != "pair":
        return lane.size(tag)
    return lane.size(tag) + 80 * ((1024 if tag == "packed2" else 4096) - 256)


def route_order(bits):
    lane.modes(bits)
    half = ("canonical", "single", "down") if bits == 3 else ("canonical", "single")
    return half + half[::-1]


def route_policy(tag, scheme):
    if scheme != "cross128" or not tag.startswith("packed"):
        return "canonical"
    return "down" if tag == "packed3" else "single"


def calls(tag, *, grouped, scheme="pair", route="canonical"):
    extra(scheme)
    prefix = f"{'lane' if scheme == 'same' else scheme}{5 * lane.width(tag)}_"
    if scheme in EXPANDED:
        prefix = f"sign128_{lane.word_width(tag, sign128=True)}_"
    ev.check(route in ("canonical", "single", "down"), "Unknown signed route")
    if route != "canonical":
        ev.check(
            not grouped and tag.startswith("packed") and scheme in EXPANDED,
            "Single-row tables need compact signs",
        )
        if route == "down":
            ev.check(tag == "packed3", "Expected compact 31-bit signs")
            return [prefix + "up", prefix + "token_down"] * 40
        prefix += "token_"
    if grouped:
        return ["lane_jobs", prefix + "batch_up", prefix + "batch_down"] * 40
    return [prefix + "up", prefix + "down"] * 40


def examine(d, bits, *, scheme="pair"):
    ev.check(d.get("scheme", "pair") == scheme, "Wrong table family")

    def spec(tag):
        return (
            size(tag, scheme=scheme),
            calls(tag, grouped=False, scheme=scheme, route=route_policy(tag, scheme)),
            calls(tag, grouped=True, scheme=scheme),
        )

    return paired_passes(d, bits, spec)


def paired_passes(d, bits, spec, *, order=None):
    """Compare the first two full answer sets, then all fixed traces in reverse."""
    order = lane.order(bits) if order is None else order
    ev.check(
        [p["mode"] for p in d["passes"]] == list(order), "Wrong forward/reverse order"
    )
    initial = d["passes"][0]
    first = initial["answers"]
    ev.check(len(first) == 450, "Incomplete answer set")
    for i, p in enumerate(d["passes"]):
        tag = p["mode"]
        width, decode, prefill = spec(tag)
        ev.check(
            p["bytes"] == width
            and p["decode"] == prompt.stamp(decode)
            and p["prefill"] == {k: prompt.stamp(prefill) for k in ev.CASES}
            and p["inputs"] == {k: v[1] for k, v in ev.CASES.items()}
            and p["traces"].keys() == ev.CASES.keys()
            and p["traces"] == initial["traces"]
            and len(p["runs"]) == 2 * prompt.REPS,
            "Changed storage, launches, traces or prompt",
        )
        for case, v in p["traces"].items():
            ev.trace(v, case)
        for j in range(0, len(p["runs"]), 2):
            lane.base.timing(p["runs"][j : j + 2], p["traces"])
        if i < 2:
            ev.check(
                p["answers"] == first and lane.base.prefix.positive(p["validation_ns"]),
                "Changed IDs, logits, answer or cache",
            )
        else:
            ev.check(
                "answers" not in p and "validation_ns" not in p, "Unexpected replay"
            )
    return first


def single_route(d, bits):
    """Verify all captures against the full independent padded trace."""
    scheme = d.get("scheme")
    if scheme != "cross128":
        ev.check("single_route" not in d, "Unexpected token comparison")
        return {}
    rows = d.get("single_route", [])
    ev.check(
        [p["mode"] for p in rows] == list(route_order(bits)), "Wrong single-row order"
    )
    tag = f"packed{bits}"
    reference = d["passes"][1]
    for p in rows:
        expected = calls(tag, grouped=False, scheme=scheme, route=p["mode"])
        ev.check(
            p["bytes"] == size(tag, scheme=scheme)
            and p["decode"] == prompt.stamp(expected)
            and p["prefill"] == reference["prefill"]
            and p["inputs"] == reference["inputs"]
            and p["traces"] == reference["traces"]
            and "answers" not in p
            and "validation_ns" not in p
            and len(p["runs"]) == 2 * prompt.REPS,
            "Changed signed tables, launches or state",
        )
        for j in range(0, len(p["runs"]), 2):
            lane.base.timing(p["runs"][j : j + 2], reference["traces"])

    def comparison(base, candidate):
        return prompt.summary(
            {"passes": rows}, stream=True, arms_order=(base, candidate)
        )

    result = {"single_route": comparison("canonical", "single")}
    if bits == 3:
        result["down_only"] = comparison("canonical", "down")
        result["down_vs_both"] = comparison("single", "down")
    return result


def audit(d, inputs, git, bits, *, scheme="pair"):
    refs, controls = inputs
    conversion = lane.checks(
        d,
        refs,
        git,
        bits,
        SOURCES | extra(scheme),
        expected_sample=item(refs[4], bits, scheme)["words"],
        sign128=scheme in EXPANDED,
    )
    ev.check(
        d["peak"] >= size(f"wide{bits}", scheme=scheme)
        and d["controls"] == {k: v["verified"] for k, v in controls.items()},
        "Wrong controls or peak",
    )
    first = examine(d, bits, scheme=scheme)
    quality = lane.base.quality(first, panel.INDICES, *refs[1:3])
    results = [r["result"] for r in first]
    grades = holdout.validate(
        {
            "results": results,
            "profile": f"{scheme}{bits}875"
            if scheme in EXPANDED
            else f"{scheme}{bits}5",
            "revision": d["revision"],
            "protocol": refs[1]["protocol"],
        },
        refs[1],
    )
    for a, b in zip(results, controls["scalar"]["results"], strict=True):
        ev.check(
            a["ids_sha256"] == b["ids_sha256"]
            and (
                a["output_sha256"] != b["output_sha256"] or a["correct"] == b["correct"]
            )
            and (a["logits_sha256"] != b["logits_sha256"] or a == b),
            "Inconsistent scalar control",
        )
    return {
        "bits": bits,
        **({} if scheme == "pair" else {"scheme": scheme}),
        "conversion": conversion,
        "peak": d["peak"],
        "quality": quality,
        "panel": grades,
        "tokens": quality["tokens"],
        "fp32_logits": ev.V * quality["tokens"],
        "cache_values": sum(
            ev.cache_size(x["cache"], x["prompt"] + x["result"]["length"] - 1)
            for x in first
        ),
        "proof": ev.fingerprint(first),
        "bootstrap": {
            "draws": panel.paired.REPEATS,
            "seed": panel.paired.SEED,
            "clusters": 350,
        },
        "contrasts": panel.contrasts(
            controls, results, controls=(*panel.CONTROLS, "scalar")
        ),
        "storage": {
            name: {
                "bytes": size(name, scheme=scheme),
                "bits": 8 * size(name, scheme=scheme) / budgets.PARAMETERS,
            }
            for name in lane.modes(bits)
        },
        **prompt.summary(d, stream=True, arms_order=lane.modes(bits)),
        **single_route(d, bits),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", nargs="?", type=Path)
    p.add_argument("--scheme", choices=SCHEMES, default="pair")
    p.add_argument("--inputs", type=Path, default=OUT.parent)
    p.add_argument("--bits", type=int, choices=(2, 3), required=True)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    if a.folder is None:
        a.folder = a.inputs / (a.scheme + "-model")
    result = audit(
        ev.read(a.folder / f"model{a.bits}.json"),
        references(a.inputs, a.git, a.bits, scheme=a.scheme),
        a.git,
        a.bits,
        scheme=a.scheme,
    )
    path = a.folder / f"summary{a.bits}.json"
    if a.write:
        path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    ev.check(ev.read(path) == result, "Outdated table report")
    print(a.bits, result["quality"]["bf16"], result["speedup"]["both"]["all"])


if __name__ == "__main__":
    main()
