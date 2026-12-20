"""Pair every Qwen4 answer after changing only the order used to break ties."""

import argparse
import json
import re
import struct
import subprocess
from pathlib import Path

import evidence as ev
import holdout
import lane_quality_check as qa

OUT = ev.OUT.parent / "lane-order"
SOURCES = qa.SOURCES | {"lane_order_run.py", "lane_order_check.py"}
INDICES = qa.INDICES


ORIGINAL = "8f97d249627892cbb0d8a2ceda73ea9012c300b5"
ADDED = {"lane_order_check.py", "lane_order_run.py", "test_lane_order.py"}
CHECKERS = {"lane_model_check.py", "lane_quality_check.py"}


def same_code(d, base, git):
    ev.check(
        set(d["build"]) == set(base["build"]) and len(d["build"]) == 4,
        "Changed packages",
    )
    revisions = set()
    for k, prev in base["build"].items():
        item = d["build"][k]
        ev.check(
            prev["kernel"]["commit"] == ORIGINAL
            and prev["kernel-builder"] == item["kernel-builder"],
            "Different original or builder",
        )
        revisions.add(item["kernel"]["commit"])
    ev.check(len(revisions) == 1, "Mixed kernel revisions")
    rev = revisions.pop()
    ev.check(re.fullmatch("[0-9a-f]{40}", rev), "Invalid revision")
    for name, digest in base["sources"].items():
        if name not in CHECKERS:
            ev.check(d["sources"][name] == digest, "Changed co-measurement source")
    if git:
        paths = subprocess.check_output(
            [
                "git",
                "-C",
                ev.ROOT,
                "diff",
                "--name-only",
                "--no-renames",
                ORIGINAL,
                rev,
                "--",
                "kernels",
            ],
            text=True,
        ).splitlines()
        expected = {str((ev.HERE / v).relative_to(ev.ROOT)) for v in (ADDED | CHECKERS)}
        ev.check(set(paths) == expected, "Different kernels or runner")


def mask(bits):
    ev.check(type(bits) is int and bits in (2, 3), "Expected two or three symbol bits")
    return ((1 << bits) - 1) * 0x11111111 | 0x8888


# Each group is in logical lane order. These are synthetic raw BF16 bits,
# separate from the corpus counts, chosen to isolate different kinds of ties.
CASES = {
    2: {
        "order": [14738, 47506, 15456, 48224, 14757, 47525, 15174, 47942],
        "midpoint": [15172, 48317, 48054, 15421, 15616, 48317, 48054, 15421],
        "zero": [0] * 8,
    },
    3: {
        "order": [15358, 48126, 14613, 47381, 15037, 47805, 15425, 48193],
        "midpoint": [48304, 48342, 48266, 48147, 47823, 15293, 15459, 15552],
        "zero": [0] * 8,
    },
}


def as_bits(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]


def value(w):
    return struct.unpack("<f", struct.pack("<I", w))[0]


def rn(x):
    return value(as_bits(x))


def scores(raw, levels):
    serial, tree, words = [], [], []
    for tag, row in enumerate(levels):
        errors = []
        pair = [0, 0]
        for p, w in enumerate(raw):
            diffs = [rn(value(w << 16) - value(q << 16)) for q in row]
            distances = [rn(d * d) for d in diffs]
            best = min(distances)
            errors.append(best)
            tied = [j for j, e in enumerate(distances) if e == best]
            for h, digit in enumerate((tied[0], tied[-1])):
                pair[h] |= (digit | (((tag >> p) & 1) << 3)) << (4 * p)
        words.append(pair)
        total = 0.0
        for term in errors:
            total = rn(total + term)
        serial.append(total)
        while len(errors) > 1:
            errors = [rn(a + b) for a, b in zip(errors[::2], errors[1::2], strict=True)]
        tree.append(errors[0])
    low = serial.index(min(serial))
    high = len(serial) - 1 - serial[::-1].index(min(serial))
    balanced = tree.index(min(tree))
    return {
        "first": words[low][0],
        "last": words[high][1],
        "tree_first": words[balanced][0],
        "tags": [low, high, balanced],
        "serial_fp32": list(map(as_bits, serial)),
        "tree_fp32": list(map(as_bits, tree)),
    }


def probe(fit, bits):
    return {
        k: dict(bf16=w, **scores(w, fit["grids"][str(bits)]))
        for k, w in CASES[bits].items()
    }


def read(root, bits, git, refs=None):
    inputs = qa.references(root, git, bits, refs)
    baseline = ev.read(root / "lane-quality" / f"panel{bits}.json")
    qa.audit(baseline, inputs, git, bits)
    cpu = ev.read(root / "lane-ties.json")
    digest = cpu.pop("verified")
    ev.check(
        ev.fingerprint(cpu) == digest
        and cpu["model"] == ev.REVISION
        and cpu["fit"] == inputs[0][4]["verified"]
        and len(cpu["matrices"]) == 80,
        "Wrong CPU experiment",
    )
    return inputs[0], baseline, cpu | {"verified": digest}


def sample(cpu, bits):
    row = cpu["sample"]["bits"][str(bits)]
    ev.check(
        row["first"] == qa.lane.fit.WORDS[str(bits)] and row["first"] != row["last"],
        "Wrong comparison sample",
    )
    ev.sha(row["last"])
    return row["last"]


def compare_weights(d, base, cpu, bits):
    tag = f"packed{bits}"
    old, new, evidence = base["matrices"], d["matrices"], cpu["matrices"]
    ev.check(
        len(evidence) == len(old) == len(new) == 80, "Incomplete weight comparison"
    )
    for left, right, check in zip(old, new, evidence, strict=True):
        codes = check["bits"][str(bits)]
        ev.check(
            all(left[k] == right[k] == check[k] for k in ("layer", "side", "input"))
            and left["canonical"] == codes["first"]
            and right["canonical"] == codes["last"],
            "CPU and GPU disagree about the selected code",
        )
        ev.check(
            (left["stores"][tag]["sha256"] != right["stores"][tag]["sha256"])
            == (codes["first"] != codes["last"]),
            "Unexpected compact code change",
        )
    ev.check(d["sample"] == sample(cpu, bits), "Incorrect sample codes")


def matched(a, b):
    p = a["result"]
    q = b["result"]
    ev.check(
        a["index"] == b["index"]
        and a["prompt"] == b["prompt"]
        and all(p[k] == q[k] for k in ("task", "subject", "row", "ids_sha256")),
        "Unpaired answers",
    )
    same = p["output_sha256"] == q["output_sha256"]
    logits = p["logits_sha256"] == q["logits_sha256"]
    cache = a["cache"] == b["cache"]
    ev.check(
        (not logits or p == q)
        and (not same or all(p[k] == q[k] for k in ("correct", "length", "eos"))),
        "Conflicting answers",
    )
    return {
        "same_ids": same,
        "same_scores": logits,
        "same_cache": cache,
        "ids_same_scores_changed": same and not logits,
        "right_to_right": not same and p["correct"] and q["correct"],
        "wrong_to_wrong": not same and not p["correct"] and not q["correct"],
        "gained": not p["correct"] and q["correct"],
        "lost": p["correct"] and not q["correct"],
    }


def differences(a, b):
    flags = [matched(x, y) for x, y in zip(a, b, strict=True)]
    return {k: sum(v[k] for v in flags) for k in flags[0]}


def report(d, inputs, git, bits):
    refs, base, cpu = inputs
    ev.check(
        d["policy"]
        == {"bits": bits, "tag": "last", "symbol": "last", "invert": mask(bits)}
        and d["control"] == base["verified"]
        and d["cpu"] == cpu["verified"],
        "Wrong order or baseline",
    )
    ev.check(d["probe"] == probe(refs[4], bits), "Changed assignment witnesses")
    conversion = qa.lane.checks(
        d,
        refs,
        git,
        bits,
        SOURCES,
        compact_only=True,
        expected_sample=sample(cpu, bits),
    )
    same_code(d, base, git)
    compare_weights(d, base, cpu, bits)
    ev.check(
        d["bytes"] == qa.lane.size(f"packed{bits}")
        and d["calls"] == qa.lane.calls(f"packed{bits}")
        and qa.lane.base.prefix.positive(d["validation_ns"]),
        "Unexpected target decoder",
    )
    rows = d["answers"]
    first = base["passes"][0]["answers"]
    quality = qa.lane.base.quality(rows, INDICES, *refs[1:3])
    results = [v["result"] for v in rows]
    counts = holdout.validate(
        {
            "revision": d["revision"],
            "profile": f"lane{bits}5",
            "protocol": refs[1]["protocol"],
            "results": results,
        },
        refs[1],
    )
    change = differences(first, rows)
    groups = {
        task: differences(
            [x for x in first if x["result"]["task"] == task],
            [x for x in rows if x["result"]["task"] == task],
        )
        for task in holdout.LIMITS
    }
    labels = {"first": {"results": [v["result"] for v in first]}}
    paired = qa.contrasts(labels, results, controls=("first",))["first"]
    ev.check(
        paired["gained"] == change["gained"]
        and paired["lost"] == change["lost"]
        and paired["same_output"] == change["same_ids"]
        and paired["correct"] == sum(v["correct"]["correct"] for v in counts.values()),
        "Wrong paired comparison",
    )
    return {
        "conversion": conversion,
        "bits": bits,
        "correct": paired["correct"],
        "baseline": paired["baseline"],
        "differences": change,
        "tasks": groups,
        "quality": quality,
        "paired": paired,
        "input_tokens": sum(x["prompt"] for x in rows),
        "fp32_logits": ev.V * quality["tokens"],
        "cache_elements": sum(
            ev.cache_size(x["cache"], x["prompt"] + x["result"]["length"] - 1)
            for x in rows
        ),
        "peak": d["peak"],
        "draws": qa.paired.REPEATS,
        "seed": qa.paired.SEED,
        "clusters": 350,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--git", action="store_true")
    p.add_argument("--inputs", type=Path, default=ev.OUT.parent)
    p.add_argument("--folder", type=Path, default=OUT)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    out = {}
    for bits in (2, 3):
        r = ev.read(a.folder / f"panel{bits}.json")
        out[str(bits)] = report(r, read(a.inputs, bits, a.git), a.git, bits)
        print(bits, out[str(bits)]["correct"], out[str(bits)]["differences"])
    path = a.folder / "summary.json"
    if a.write:
        path.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    ev.check(ev.read(path) == out, "Different tie comparison")


if __name__ == "__main__":
    main()
