"""Audit exact compact-vs-padded Qwen4 inference and separate BF16 quality."""

import argparse
import json
from pathlib import Path

import budgets
import evidence as ev
import holdout
import lane_fit_check as fit
import nested_check as base
import retrieval_check
import search_check

OUT = ev.OUT.parent / "lane-model"
INDICES = base.INDICES
SHAPES = base.prefix.SHAPES
SOURCES = base.SOURCES | {
    "lane_model_run.py",
    "lane_model_check.py",
    "lane_fit_check.py",
    "adaptive_check.py",
    "fit_lanes.rs",
}


def references(root, git):
    refs = base.references(root, git)
    original = ev.read(root / "nested/result.json")
    base.audit(original, refs, git)
    fitted = ev.read(root / "lane-fit/result.json")
    fit.audit(fitted, git=git)
    return *refs[:4], fitted, original["matrices"]


def modes(bits):
    ev.check(type(bits) is int and bits in (2, 3), "Choose two- or three-bit symbols")
    return [f"wide{bits}", f"packed{bits}"]


def order(bits):
    layout = modes(bits)
    return layout + layout[::-1]


def width(name):
    ev.check(name in modes(2) + modes(3), "Unknown layout")
    return 8 if name.startswith("wide") else 2 * int(name[-1]) + 1


def calls(name):
    n = width(name) * 5
    return [f"lane{n}_up", f"lane{n}_down"] * 40


def size(name):
    return base.widths.FIXED + budgets.EXPERTS * width(name) // 16 + 80 * 256


def word_width(name, *, sign128=False):
    """Physical bits per eight weights, excluding the decoder table."""
    half = width(name)
    if sign128 and not name.startswith("wide"):
        return 8 * int(name[-1]) + 7
    return 4 * half


def matrices(d, expected, *, compact_only=False, expected_sample=None, sign128=False):
    bits = d["bits"]
    layout = modes(bits)
    if expected_sample is None:
        expected_sample = fit.WORDS[str(bits)]
    if compact_only:
        layout = layout[1:]
    ev.check(
        len(d["matrices"]) == 80 and d["sample"] == expected_sample,
        "Missing matrices or changed CPU sample",
    )
    seen = set()
    encode = 0
    times = {tag: 0 for tag in layout}
    digests = []
    for i, (raw, original) in enumerate(zip(d["matrices"], expected, strict=True)):
        side = list(SHAPES)[i % 2]
        m, k = SHAPES[side]
        ev.check(
            raw["input"] == original["input"]
            and raw["layer"] == i // 2
            and raw["side"] == side,
            "Different source weights",
        )
        ev.check(
            list(raw["stores"]) == layout and base.prefix.positive(raw["encode_ns"]),
            "Different layouts or timing",
        )
        encode += raw["encode_ns"]
        ev.sha(raw["canonical"])
        seen.add(raw["canonical"])
        digests.append(raw["canonical"])
        for name, z in raw["stores"].items():
            ev.check(
                base.prefix.positive(z["ns"])
                and z["values"] == 256 * m * k
                and z["bytes"] == z["values"] * word_width(name, sign128=sign128) // 64,
                "Invalid byte count or tile time",
            )
            ev.sha(z["sha256"])
            seen.add(z["sha256"])
            times[name] += z["ns"]
    ns = encode + sum(times.values())
    ev.check(
        len(seen) == 80 * (len(layout) + 1)
        and base.prefix.positive(d["prepare_ns"])
        and ns < d["prepare_ns"],
        "Missing conversion or duplicate payload",
    )
    return {
        "canonical": ev.fingerprint(digests),
        "encode_s": encode / 1e9,
        "pack_s": {k: v / 1e9 for k, v in times.items()},
        "prepare_s": d["prepare_ns"] / 1e9,
        "checked_values": budgets.EXPERTS,
    }


def checks(
    d,
    refs,
    git,
    bits,
    sources,
    *,
    compact_only=False,
    expected_sample=None,
    sign128=False,
):
    ref, panel, _channel, sha, fitted, expected = refs
    retrieval_check.provenance(d, ref, sources, git, builds=search_check.BUILDS)
    ev.check(
        d["bits"] == bits
        and d["source"] == sha
        and d["fit"] == fitted["verified"]
        and d["panel"] == panel["verified"]
        and d["inputs"] == holdout.INPUT_SHA
        and d["capacity"] == 2048,
        "Wrong model, split or prompt suite",
    )
    ev.check(
        type(d["peak"]) is int and d["peak"] >= size(f"packed{bits}"),
        "Invalid memory peak",
    )
    return matrices(
        d,
        expected,
        compact_only=compact_only,
        expected_sample=expected_sample,
        sign128=sign128,
    )


def audit(d, refs, git, bits):
    conversion = checks(d, refs, git, bits, SOURCES)
    ev.check(
        d["order"] == order(bits) and [x["mode"] for x in d["passes"]] == d["order"],
        "Changed carrier order",
    )
    initial = d["passes"][0]
    for i, x in enumerate(d["passes"]):
        tag = x["mode"]
        ev.check(
            x["target_bytes"] == size(tag)
            and x["calls"] == calls(tag)
            and x["inputs"] == {k: v[1] for k, v in ev.CASES.items()}
            and x["traces"].keys() == ev.CASES.keys()
            and ("answers" in x) == (i < 2),
            "Wrong target or invocation count",
        )
        for case, item in x["traces"].items():
            ev.trace(item, case)
        base.timing(x["runs"], x["traces"])
        ev.check(
            initial["traces"] == x["traces"]
            and initial["answers"] == x.get("answers", initial["answers"]),
            "Mismatch in token, logit, grade or cache",
        )
    quality = base.quality(initial["answers"], INDICES, refs[1], refs[2])
    timing = {}
    for tag in modes(bits):
        rounds = [x for x in d["passes"] if x["mode"] == tag]
        rows = [v for r in rounds for v in r["runs"]]
        timing[tag] = {
            "target_bytes": size(tag),
            "bits": 8 * size(tag) / budgets.PARAMETERS,
            "rates": base.rates([v for row in rows for v in row.values()]),
            "pairs": [
                base.rates([v for r in p["runs"] for v in r.values()]) for p in rounds
            ],
            "cases": {k: base.rates([row[k] for row in rows]) for k in ev.CASES},
        }
    a, b = timing.values()
    return {
        "conversion": conversion,
        "peak": d["peak"],
        "quality": quality,
        "timing": timing,
        "speedup": b["rates"]["all"] / a["rates"]["all"],
        "pairs": [
            y["all"] / x["all"] for x, y in zip(a["pairs"], b["pairs"], strict=True)
        ],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", nargs="?", type=Path, default=OUT)
    p.add_argument("--inputs", type=Path, default=OUT.parent)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    p.add_argument("--bits", type=int, choices=(2, 3))
    a = p.parse_args()
    refs = references(a.inputs, a.git)
    for b in [a.bits] if a.bits else (2, 3):
        result = audit(ev.read(a.folder / f"model{b}.json"), refs, a.git, b)
        dst = a.folder / f"summary{b}.json"
        if a.write:
            dst.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        ev.check(ev.read(dst) == result, "Old lane model report")
        print("Expert symbols", b, result["speedup"], result["quality"]["bf16"])


if __name__ == "__main__":
    main()
