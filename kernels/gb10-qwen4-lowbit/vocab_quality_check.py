"""Check calibration-free vocabulary projections on frozen Qwen 4 hidden states."""

import argparse
import json
import math
from pathlib import Path

import basalt_quality_check as base
import budgets
import expert_quality_check as control
import retrieval_check
import search_check
from basalt_quality_check import ev

FOLDER = ev.OUT.parent / "vocab-quality"
SOURCES = base.SOURCES | {
    "vocab_quality_run.py",
    "vocab_quality_check.py",
    "expert_quality_check.py",
    "budgets.py",
}
HEAD = "lm_head.weight"
NORM = "model.language_model.hyper_connection_mixer.hc_norm.weight"
ORIGINAL = {
    HEAD: "a29b3d574cd7253a4c0dee370b69f27ce6cfbed69bc537c6680423ed0e4d54e3",
    NORM: "f90b5e282032249564d8cc3da9da4636336facef7b6503bb6a834c7c8293bbf4",
}
ANCHORS = {
    "channel4": "1eecdebf83a77cea90201bec90f3a23d990543160bbc3be03b3e475a405f1252",
    "ring-mid": "7c1aa7b8adfa9f513e934e271cc7ffbb1f07b535ffa173c175bc66afcf0b5b8c",
}
TOTAL = {"channel4": 27_743_878_904, "ring-mid": 24_907_762_936}
VISION = 446_571_248
MODES = ("w4", "norm4", "int8", "bf16")
SHAPE = (97, 2560, 2048)


def head_bytes():
    n, m, k = SHAPE
    w4 = n * m * (k // 2 + 4 * (k // 32)) + n * k * 2
    return {
        "w4": w4,
        "norm4": w4,
        "int8": n * m * (k + 2 * (k // 128)),
        "bf16": n * m * k * 2,
    }


def payload(profile):
    size = head_bytes()

    def count(head):
        total = TOTAL[profile] - size["w4"] + head
        text = total - VISION * 2
        return {
            "bytes": total,
            "text_bytes": text,
            "bpw": total * 8 / budgets.PARAMETERS,
            "text_bpw": text * 8 / (budgets.PARAMETERS - VISION),
        }

    return {mode: count(n) for mode, n in size.items()}


def baseline(inputs, profile, git):
    d = ev.read(inputs / "basalt-quality" / (profile + ".json"))
    base.audit(d, inputs, profile, git)
    ev.check(d["verified"] == ANCHORS[profile], "Changed Channel4/W3 anchor")
    return d


def projection(info):
    ev.check(
        info["inputs"] == ORIGINAL
        and info["bytes"] == head_bytes()
        and set(info["dense"]) == set(MODES)
        and info["dense"]["bf16"] == ORIGINAL[HEAD],
        "Different vocabulary projection",
    )
    for key in (info["importance"], *info["dense"].values()):
        ev.sha(key)
    ev.check(len(set(info["dense"].values())) == 4, "Repeated vocabulary weights")
    error = info["error"]
    ev.check(set(error) == set(MODES), "Missing distortion")
    for mode, e in error.items():
        ev.check(
            type(e) is list
            and len(e) == 2
            and all(type(x) is float and math.isfinite(x) and 0 <= x < 1 for x in e)
            and all((x == 0) == (mode == "bf16") for x in e),
            "Invalid distortion",
        )


def verify_scores(scores, profile, old):
    ev.check(set(scores) == set(MODES) and scores["w4"] == old, "Changed W4 control")
    ref = base.reference(old)
    for mode in MODES:
        rows = scores[mode]
        ev.check(base.reference(rows) == ref, "Different prompts or target spans")
        for row in rows:
            base.validate_row(row, profile)
            ev.check(set(row) == set(old[0]), "Unexpected record format")
    for group in zip(*(scores[m] for m in MODES), strict=True):
        ev.check(len({v["bf16"] for v in group}) == len(MODES), "Duplicated logits")


def audit(d, inputs, profile, git):
    old = baseline(inputs, profile, git)
    target, source, _ = base.target(inputs, profile, git)
    retrieval_check.provenance(d, target, SOURCES, git, builds=search_check.BUILDS)
    ev.check(
        d["source"] == source
        and d["control"] == old["verified"]
        and d["profile"] == profile
        and d["suite"] == base.suite.META
        and d["disk"] == payload(profile)
        and len({v["kernel"]["commit"] for v in d["build"].values()}) == 1
        and type(d["peak"]) is int
        and 0 < d["peak"] < 92 * 2**30,
        "Wrong weights, capacity or build",
    )
    projection(d["projection"])
    ev.check(
        len(d["hidden"]) == 410 and len(set(d["hidden"])) == 410,
        "Incomplete hidden states",
    )
    for h in d["hidden"]:
        ev.sha(h)
    verify_scores(d["scores"], profile, old["scores"])


def compare(d):
    rows = [d["scores"][m] for m in MODES]
    intervals = control.paired([[base.totals([r]) for r in seq] for seq in rows])
    metrics = [base.aggregate(seq) for seq in rows]
    report = {}
    for i, mode in enumerate(MODES):
        change = (
            {
                k: {"point": metrics[i][k] - metrics[0][k], "interval": q}
                for k, q in intervals[i - 1].items()
            }
            if i
            else {}
        )
        report[mode] = {
            "metrics": metrics[i],
            "delta": change,
            "storage": d["disk"][mode],
        }
    return report


def report(data):
    a, b = data.values()
    ev.check(
        a["projection"] == b["projection"]
        and a["sources"] == b["sources"]
        and a["build"] == b["build"]
        and a["hidden"] != b["hidden"],
        "Different head experiment or missing second model",
    )
    return {p: compare(d) for p, d in data.items()}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=FOLDER)
    p.add_argument("--inputs", type=Path, default=ev.OUT.parent)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    data = {}
    for key in ANCHORS:
        d = ev.read(a.folder / (key + ".json"))
        audit(d, a.inputs, key, a.git)
        data[key] = d
    result = report(data)
    dst = a.folder / "summary.json"
    if a.write:
        with dst.open("x") as f:
            json.dump(result, f, indent=2, allow_nan=False)
            f.write("\n")
    ev.check(ev.read(dst) == result, "Wrong vocabulary comparison")
    for profile, row in result.items():
        for mode, col in row.items():
            print(
                profile,
                mode,
                col["metrics"]["top1"],
                col["metrics"]["kl"],
                col["metrics"]["ppl_ratio"],
            )
