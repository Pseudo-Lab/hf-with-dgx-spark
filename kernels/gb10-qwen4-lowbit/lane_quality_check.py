"""Check all 450 answers in both physical layouts of one signed table."""

import argparse
import json
from pathlib import Path

import answer_effects
import answer_time
import blend_check as blend
import evidence as ev
import holdout
import lane_model_check as lane
import paired

OUT = lane.OUT.parent / "lane-quality"
SOURCES = lane.SOURCES | {
    "lane_quality_run.py",
    "lane_quality_check.py",
    "answer_effects.py",
    "answer_time.py",
    "paired.py",
    "blend_check.py",
}
INDICES = list(range(450))
CONTROLS = ("reference", "ring-mid", "channel4", "microscale")


def references(root, git, bits, refs=None):
    refs = lane.references(root, git) if refs is None else refs
    anchor = ev.read(root / "lane-model" / f"model{bits}.json")
    lane.audit(anchor, refs, git, bits)
    records = blend.references(root, git)
    labels = dict(
        zip(
            CONTROLS,
            (refs[1], records["w3_labels"], refs[2], records["p4_labels"]),
            strict=True,
        )
    )
    return refs, anchor, labels


def identities(d, anchor, labels):
    ev.check(
        d["trial"] == anchor["verified"]
        and d["controls"] == {k: v["verified"] for k, v in labels.items()},
        "Changed comparison inputs",
    )
    for a, b in zip(d["matrices"], anchor["matrices"], strict=True):
        ev.check(
            a["canonical"] == b["canonical"]
            and all(
                a["stores"][k]["sha256"] == b["stores"][k]["sha256"]
                for k in b["stores"]
            ),
            "Different expert payload",
        )


def runs(d, anchor, bits):
    layout = lane.modes(bits)[::-1]
    ev.check([x["mode"] for x in d["passes"]] == layout, "Expected both stores")
    control = anchor["passes"][0]
    first = d["passes"][0]["answers"]
    for row in d["passes"]:
        name = row["mode"]
        ev.check(
            row["calls"] == lane.calls(name)
            and row["bytes"] == lane.size(name)
            and row["traces"] == control["traces"]
            and len(row["answers"]) == 450
            and row["answers"] == first
            and lane.base.prefix.positive(row["validation_ns"]),
            "Mismatch in answer, score, cache, trace or execution",
        )
    ev.check(
        [first[j] for j in lane.INDICES] == control["answers"], "Prior answer changed"
    )
    return first


def contrasts(labels, results, *, controls=CONTROLS):
    # Resample each KMMLU subject separately. The two languages of one
    # arithmetic problem are redrawn together, also in the overall interval.
    counts = {"": 100, **holdout.COUNTS}
    groups = [counts[k] for k in sorted(counts)]
    keys, current = answer_time.cluster(results, [0] * len(results))
    ev.check(len(keys) == 350 and len(results) == 450, "Unexpected question count")
    out = {}
    for name in controls:
        ref = labels[name]["results"]
        order, base = answer_time.cluster(ref, [0] * len(ref))
        ev.check(keys == order, "Unmatched questions")
        diff = [a[0] - b[0] for a, b in zip(current, base, strict=True)]
        deltas = [
            100 * sum(map(diff.__getitem__, pick)) / 450
            for pick in paired.draws(groups, paired.REPEATS, paired.SEED)
        ]
        tasks = {}
        for task in holdout.LIMITS:
            rows = [r for r in results if r["task"] == task]
            before = [r for r in ref if r["task"] == task]
            cell = answer_effects.compare(before, rows)
            cell["before"] = sum(z["correct"] for z in before)
            cell["after"] = sum(z["correct"] for z in rows)
            if task == "kmmlu":
                cell["margin"] = answer_effects.margin(
                    list(zip(before, rows, strict=True))
                )
            tasks[task] = cell
        out[name] = {
            "tasks": tasks,
            "delta_pp": 100 * sum(diff) / 450,
            "interval_pp": paired.interval(deltas),
            "correct": sum(x["correct"] for x in results),
            "baseline": sum(x["correct"] for x in ref),
            **{
                key: sum(z[key] for z in tasks.values())
                for key in (
                    "gained",
                    "lost",
                    "same_output",
                    "changed_both_right",
                    "changed_both_wrong",
                )
            },
        }
    return out


def audit(d, inputs, git, bits):
    refs, anchor, labels = inputs
    conversion = lane.checks(d, refs, git, bits, SOURCES)
    identities(d, anchor, labels)
    first = runs(d, anchor, bits)
    quality = lane.base.quality(first, INDICES, *refs[1:3])
    results = [r["result"] for r in first]
    panel = holdout.validate(
        {
            "results": results,
            "profile": f"lane{bits}5",
            "revision": d["revision"],
            "protocol": refs[1]["protocol"],
        },
        refs[1],
    )
    return {
        "bits": bits,
        "conversion": conversion,
        "peak": d["peak"],
        "quality": quality,
        "panel": panel,
        "tokens": quality["tokens"],
        "fp32_logits": ev.V * quality["tokens"],
        "cache_values": sum(
            ev.cache_size(x["cache"], x["prompt"] + x["result"]["length"] - 1)
            for x in first
        ),
        "proof": ev.fingerprint(first),
        "bootstrap": {"draws": paired.REPEATS, "seed": paired.SEED, "clusters": 350},
        "contrasts": contrasts(labels, results),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", nargs="?", type=Path, default=OUT)
    p.add_argument("--inputs", type=Path, default=OUT.parent)
    p.add_argument("--bits", type=int, choices=(2, 3), default=3)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    result = audit(
        ev.read(a.folder / f"panel{a.bits}.json"),
        references(a.inputs, a.git, a.bits),
        a.git,
        a.bits,
    )
    path = a.folder / f"summary{a.bits}.json"
    if a.write:
        path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    ev.check(ev.read(path) == result, "Outdated quality report")
    print(
        a.bits,
        result["quality"]["bf16"],
        result["contrasts"]["reference"]["interval_pp"],
    )


if __name__ == "__main__":
    main()
