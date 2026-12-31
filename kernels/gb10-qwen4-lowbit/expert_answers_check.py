"""Audit calibration-free answer shifts separately from exact CUDA Rust execution."""

import argparse
import json
from functools import lru_cache
from pathlib import Path

import expert_quality_check as quality
import holdout
import lane_draft_check as draft
import lane_quality_check as panel
import retrieval_check
import search_check
from expert_quality_check import ev

PROFILES = quality.PROFILES
ORDER = ("draft", "plain", "repeat")
FOLDER = ev.OUT.parent / "expert-answers"
SOURCES = (
    draft.SOURCES
    | quality.LOADERS
    | {
        "expert_answers_run.py",
        "expert_answers_check.py",
        "dash_run.py",
        "nested_run.py",
        "many_run.py",
        "h16_run.py",
    }
)
INDICES = panel.INDICES


@lru_cache(maxsize=2)
def controls(inputs, git):
    ref, base, channel, *_ = panel.lane.base.references(inputs, git)
    old = panel.blend.references(inputs, git)
    ev.check(old["original"]["verified"] == base["verified"], "Unrelated BF16 panel")
    return ref, {"reference": base, "ring-mid": old["w3_labels"], "channel4": channel}


def config(active):
    d = draft.config(active)
    del d["grouped"]
    d["target"] = "ring-mid"
    d["rust_w3"] = active
    return d


def graphs(d, active):
    expected = draft.compact.layout(draft.compact.LARGE) if active else None
    ev.check(
        d["config"] == config(active)
        and d["layout"] == expected
        and d["rust_matrices"] == (80 if active else 0),
        "Unexpected graphs",
    )
    calls = d["calls"]
    if active:
        ev.check(
            len(calls) >= 640
            and len(calls) % 80 == 0
            and calls == ["w3_up", "w3_down"] * (len(calls) // 2),
            "Missing W3 CUDA Rust graphs",
        )
    else:
        ev.check(not calls, "Unexpected W3 CUDA Rust graphs")


def answers(d, labels):
    rows = d["answers"]
    base = labels["reference"]
    stats = panel.lane.base.quality(rows, INDICES, base, labels["channel4"])
    results = [r["result"] for r in rows]
    if d["profile"] == "ring-mid":
        ev.check(
            results == labels["ring-mid"]["results"], "Different original W3 answers"
        )
    holdout.validate(
        {
            "results": results,
            "profile": d["profile"],
            "revision": d["revision"],
            "protocol": base["protocol"],
        },
        base,
    )
    return {
        "tokens": stats["tokens"],
        "fp32_logits": ev.V * stats["tokens"],
        "cache_values": sum(
            ev.cache_size(x["cache"], x["prompt"] + x["result"]["length"] - 1)
            for x in rows
        ),
        "correct": sum(r["correct"] for r in results),
        "eos": sum(r["eos"] for r in results),
    }


def compare(d, full, phase):
    ev.check(
        full["phase"] == "draft"
        and full["profile"] == d["profile"]
        and d["build"] == full["build"]
        and d["sources"] == full["sources"]
        and full["traces"] == d["traces"]
        and full["installation"] == d["installation"],
        "Different build, weights or fixed logits/scores/cache",
    )
    rows = full["answers"]
    if phase == "draft":
        ev.check(
            d["answers"] == rows and d["proof"] == ev.fingerprint(rows), "Changed proof"
        )
    else:
        ev.check(
            "answers" not in d
            and d["baseline"] == full["verified"]
            and d["proof"] == (ev.fingerprint(rows) if phase == "plain" else None),
            "Changed scores or cache",
        )
    if phase == "plain":
        ev.check(not d["timed"], "Unexpected reference timing")
    else:
        draft.check_timing(d["timed"], rows, True)
        ev.check(
            [r["events"] for r in d["timed"]] == [r["events"] for r in full["timed"]],
            "Different proposals",
        )


def audit(d, inputs, mode, phase, git, full=None):
    ref, labels = controls(inputs, git)
    retrieval_check.provenance(d, ref, SOURCES, git, builds=search_check.BUILDS)
    quality.install(d["installation"], mode, inputs, git)
    ev.check(
        d["profile"] == mode
        and d["phase"] == phase
        and phase in ORDER
        and d["inputs"] == holdout.INPUT_SHA
        and d["controls"] == {k: v["verified"] for k, v in labels.items()}
        and len({v["kernel"]["commit"] for v in d["build"].values()}) == 1
        and 0 < d["peak"] < 100 * 2**30,
        "Changed inputs",
    )
    graphs(d, phase != "plain")
    ev.check(set(d["traces"]) == set(ev.CASES), "Missing traces")
    for name, path in d["traces"].items():
        ev.trace(path, name)
    compare(d, d if phase == "draft" else full, phase)
    if phase == "draft":
        return answers(d, labels)


def report(records, inputs, git):
    result = {}
    _, labels = controls(inputs, git)
    ref = records[0][0]
    for profile, (before, plain, after) in zip(PROFILES, records, strict=True):
        ev.check(
            before["sources"] == ref["sources"] and before["build"] == ref["build"],
            "Mixed trials",
        )
        stats = audit(before, inputs, profile, "draft", git)
        for t in (plain, after):
            audit(t, inputs, profile, "plain" if t is plain else "repeat", git, before)
        answers = [x["result"] for x in before["answers"]]
        pairs = [before["timed"], after["timed"]]
        rates = draft.compact.rust.rates
        result[profile] = {
            **stats,
            "peak": max(d["peak"] for d in (before, after)),
            "path": draft.check_timing(pairs[0], before["answers"], True),
            "arms": [rates(v, answers)["all"] for v in pairs],
            "pooled": rates(pairs[0] + pairs[1], answers * 2),
            "quality": panel.contrasts(
                labels, answers, controls=("reference", "ring-mid", "channel4")
            ),
        }
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=FOLDER)
    p.add_argument("--inputs", type=Path, default=ev.OUT.parent)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    records = [
        [ev.read(a.folder / (k + "-" + phase + ".json")) for phase in ORDER]
        for k in PROFILES
    ]
    out = report(records, a.inputs, a.git)
    dest = a.folder / "summary.json"
    if a.write:
        with dest.open("x") as f:
            json.dump(out, f, allow_nan=False, indent=2)
            f.write("\n")
    ev.check(ev.read(dest) == out, "Wrong summary")
    for name, d in out.items():
        print(name, d["correct"], d["pooled"]["all"])
