"""Recheck which Qwen4 expert substitutions change the first answer digit.

This is a controlled diagnostic on questions already seen. It never chooses
weights for a deployed model, and it makes no claims about throughput.
"""

import argparse
import json
import re
import struct
from pathlib import Path

import evidence as ev
import queue_arithmetic_check as arithmetic
import retrieval_check
import search_check

OUT = arithmetic.OUT.parent / "arithmetic-swap"
MODELS = ("ring-mid", "channel4")
QUESTIONS = (42, 43, 44)
NAMES = tuple(f"{i}.{direction}" for i in range(40) for direction in ("up", "down"))
ALL = (1 << 80) - 1
OTHER = 12_272_094_456
EXPERT = re.compile(
    r"model\.language_model\.layers\.(\d+)\.mlp\.experts\.(up|down)\.(low|high|column|scale|bias)"
)
SOURCES = arithmetic.SOURCES | {"arithmetic_swap_check.py", "arithmetic_swap_run.py"}


def options(p):
    arithmetic.code.queue.args(p)
    p.add_argument("--arithmetic", type=Path, default=arithmetic.OUT)


def controls(a):
    settings = argparse.Namespace(**(vars(a) | {"folder": a.arithmetic}))
    result = arithmetic.audit(settings)
    ev.check(
        ev.read(a.arithmetic / "summary.json") == result, "Changed arithmetic reference"
    )
    refs = {k: ev.read(a.arithmetic / (k + ".json")) for k in MODELS}
    ev.check(
        refs[MODELS[0]]["inputs"] == refs[MODELS[1]]["inputs"], "Different questions"
    )
    return refs


def label(mask):
    ev.check(type(mask) is int and 0 <= mask <= ALL, "Projection mask")
    return format(mask, "020x")


def masks(same=0):
    # Both endpoints, every separate up/down swap from both endpoints,
    # each layer as a pair, both projection orders and both directions.
    changes = [0, ALL, same, same ^ ALL]
    for i in range(80):
        bit = 1 << i
        changes.extend((bit, ALL ^ bit))
        if not i % 2:
            pair = 3 << i
            changes.extend((pair, ALL ^ pair))
    for direction in (0, 1):
        prefix = 0
        for i in range(40):
            for side in (direction, 1 - direction):
                prefix |= 1 << (2 * i + side)
                changes.extend((prefix, ALL ^ prefix))
    return tuple(dict.fromkeys(label(x) for x in changes))


def inventory(manifests, refs):
    ev.check(set(manifests) == set(MODELS), "Missing model")
    groups = []
    for index, name in enumerate(MODELS):
        f = manifests[name]
        ev.check(f["sha"] == refs[name]["checkpoint"], "Changed checkpoint")
        tensors = f["tensors"]
        ev.check(len(tensors) == (1907, 1631)[index], "Incomplete checkpoint")
        sets = {k: {} for k in (*NAMES, "other")}
        for tensor, desc in tensors.items():
            fmt, shape, size, digest = desc
            ev.sha(digest)
            ev.check(
                fmt
                and all(type(x) is int and x >= 0 for x in shape)
                and type(size) is int
                and size >= 0,
                "Tensor description",
            )
            m = EXPERT.fullmatch(tensor)
            if m is None:
                ev.check(".experts." not in tensor, "Unknown projection")
                sets["other"][tensor] = desc
                continue
            group = m[1] + "." + m[2]
            ev.check(group in NAMES, "Unknown layer")
            sets[group][m[3]] = desc
        ev.check(
            len(sets["other"]) == 1507
            and sum(t[2] for t in sets["other"].values()) == OTHER,
            "Non-expert size",
        )
        for k in NAMES:
            ev.check(
                set(sets[k]) in ({"low", "high", "column", "scale", "bias"}, {"low"}),
                "Missing expert tensor",
            )
        groups.append(sets)
    a, b = groups
    diffuse = sorted(k for k, v in a["other"].items() if b["other"].get(k) != v)
    ev.check(not diffuse, "Other tensors changed " + str(diffuse[:4]))
    ev.check(
        all(len(a[k]) == 5 for k in NAMES) and sum(len(b[k]) == 1 for k in NAMES) == 69,
        "Expected W3 and Channel4",
    )
    return [k for k in NAMES if a[k] != b[k]]


def equal_floats(a, b):
    return b"".join(struct.pack("<f", x) for x in a) == b"".join(
        struct.pack("<f", x) for x in b
    )


def endpoint(sample, source):
    ev.check(
        sample["id"] == source["ids"][0]
        and equal_floats(
            sample["digits"] + [sample["score"]], source["digits"] + [source["first"]]
        ),
        "Changed anchor logits",
    )


def validate(sample):
    ev.sha(sample["digest"])
    best = sample["id"]
    digits = sample["digits"]
    z = sample["score"]
    ev.check(
        type(best) is int
        and 0 <= best < ev.V
        and len(digits) == 10
        and ev.finite(z)
        and all(ev.finite(t) and t <= z for t in digits),
        "Wrong digit summary",
    )
    if 15 <= best < 25:
        ev.check(best == 15 + digits.index(z), "Invalid maximum or tie order")
    elif best >= 25:
        ev.check(max(digits) < z, "Skipped tied digit")


def contrast(rows, source, target):
    base = rows[label(source)]
    first = base["id"]

    def sample(i):
        value = rows[label(source ^ i)]
        s = value["digits"]
        return {
            "id": value["id"],
            "four_minus_one": s[4] - s[1],
            "six_gap": s[6] - value["score"],
        }

    singles = {k: sample(1 << i) for i, k in enumerate(NAMES)}
    layers = {str(i): sample(3 << (2 * i)) for i in range(40)}
    changes = [k for k, v in singles.items() if v["id"] != first]
    pair_changes = [k for k, v in layers.items() if v["id"] != first]
    paths = []
    for direction in (0, 1):
        prefix = 0
        steps = []
        last = first
        for i in range(40):
            for side in (direction, 1 - direction):
                idx = 2 * i + side
                prefix |= 1 << idx
                v = sample(prefix)
                if v["id"] != last:
                    steps.append([NAMES[idx], v["id"]])
                    last = v["id"]
        ev.check(last == rows[label(target)]["id"], "Prefix endpoint")
        paths.append(steps)
    return {
        "base": sample(0),
        "flips": changes,
        "layer_flips": pair_changes,
        "paths": paths,
        "six": [k for k, v in singles.items() if v["id"] == 21],
    }


def audit(d, refs, git):
    retrieval_check.provenance(
        d, refs[MODELS[0]], SOURCES, git, builds=search_check.BUILDS
    )
    ev.check(
        d["references"] == {k: v["verified"] for k, v in refs.items()}
        and d["host"] == MODELS[0]
        and d["questions"] == list(QUESTIONS)
        and len({v["kernel"]["commit"] for v in d["build"].values()}) == 1
        and 0 < d["peak"] < 90 * (1 << 30),
        "Changed anchors, memory or environment",
    )
    changed = inventory(d["weights"], refs)
    ev.check(set(d["rows"]) == {str(q) for q in QUESTIONS}, "Missing controls")
    same_mask = sum(1 << j for j, k in enumerate(NAMES) if k not in changed)
    order = masks(same_mask)
    result = {
        "changed": changed,
        "unique_masks": len(order),
        "logits_per_question": len(order) * ev.V,
        "questions": {},
    }
    for q in QUESTIONS:
        row = d["rows"][str(q)]
        ev.check(list(row) == list(order), "Projection order or coverage changed")
        for v in row.values():
            validate(v)
        for i, tag in enumerate(MODELS):
            m = i * ALL
            endpoint(row[label(m)], refs[tag]["serial"][q - 10])
            for off, w in enumerate(NAMES):
                if w not in changed:
                    ev.check(
                        row[label(m)] == row[label(m ^ (1 << off))], "Layout-only shift"
                    )
            ev.check(
                row[label(m)] == row[label(m ^ same_mask)], "Equivalent projection set"
            )
        ev.check(
            d["restored"][str(q)] == row[label(0)], "Original prefill not restored"
        )
        result["questions"][str(q)] = {
            tag: contrast(row, i * ALL, (1 - i) * ALL) for i, tag in enumerate(MODELS)
        }
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    options(p)
    p.add_argument("folder", nargs="?", type=Path, default=OUT)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    result = audit(ev.read(a.folder / "result.json"), controls(a), a.git)
    path = a.folder / "summary.json"
    if a.write:
        path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    ev.check(ev.read(path) == result, "Changed counterfactuals")
    print(result)


if __name__ == "__main__":
    main()
