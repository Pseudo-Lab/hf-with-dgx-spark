"""Pair every Qwen4 answer after changing only the order used to break ties."""

import argparse
import hashlib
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


# Matrix number 2*layer is gate+up. The next is down. Group indices
# enumerate eight-value MMA lanes inside each flattened expert matrix.
LOCATIONS = {
    "2": {
        "56": {
            "30897374": {
                "input_sha256": "f261350258e04d977ebeca07bea6267333366690c4f6007df535e655adf1ce8e",
                "result_sha256": "f89d67d21ad158a53d9d9495d6a5acd8cf02c8a9f66d5f7a4a248c87995d9432",
                "tags": [9, 9, 4],
                "changed": 8,
                "serial_gap": 1,
                "tree_gap": 0,
            }
        },
        "72": {
            "48018073": {
                "input_sha256": "874681752b7f2eef8f311a7901d26e1b0d9c5d5fd8f256a96f6b450c151294e8",
                "result_sha256": "34bb1b54b4f5fc523754f354f4eba07f90a12b8ecebe3ea3fefd7243ecfb7acc",
                "tags": [2, 6, 6],
                "changed": 8,
                "serial_gap": 0,
                "tree_gap": 1,
            }
        },
        "77": {
            "25373702": {
                "input_sha256": "6c104f862ee72f0f26ce124b5fa24b6ec8bc7358d7805c56efe791dca92ef7c3",
                "result_sha256": "5089f789afab36dc16e0b9021cddc2d3769d0a77285e7ab51395a483b5d758b2",
                "tags": [6, 6, 4],
                "changed": 8,
                "serial_gap": 1,
                "tree_gap": 0,
            }
        },
    },
    "3": {
        "67": {
            "29054325": {
                "input_sha256": "62fee8870af607ead6c2d636bdcc6819f05f481d289e105e3d4536ca91827bf5",
                "result_sha256": "6f7a11ce64742d6673e0f2be8fdbb5386d2a42167c611b6ff4cec24a25933b4e",
                "tags": [6, 8, 8],
                "changed": 8,
                "serial_gap": 0,
                "tree_gap": 1,
            }
        }
    },
}
SHAPE = (("gate_up_proj", 1024, 2048), ("down_proj", 2048, 512))


def positions(i, g):
    ev.check(type(i) is int and 0 <= i < 80, "Expected an expert tensor")
    side, m, k = SHAPE[i % 2]
    ev.check(type(g) is int and 0 <= g < 256 * m * k // 8, "Expected a group of eight")
    row, code = divmod(g, k // 8)
    expert, r = divmod(row, m)
    block, lane = divmod(code, 4)
    cols = [32 * block + 2 * lane + 8 * (j // 2) + j % 2 for j in range(8)]
    return {"layer": i // 2, "side": side, "expert": expert, "row": r, "columns": cols}


def extract(root, i, g):
    where = positions(i, g)
    key = f"model.language_model.layers.{i // 2}.mlp.experts.{where['side']}"
    shards = ev.read(root / "model.safetensors.index.json")["weight_map"]
    name = shards[key]
    ev.check(
        Path(name).name == name and name.endswith(".safetensors"), "Local shard only"
    )
    _, m, k = SHAPE[i % 2]
    with (root / name).open("rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        ev.check(0 < n < 16 * 1024**2, "Wrong metadata size")
        spec = json.loads(f.read(n))[key]
        lo, hi = spec["data_offsets"]
        ev.check(
            type(lo) is type(hi) is int
            and 0 <= lo < hi
            and hi - lo == 512 * m * k
            and spec["dtype"] == "BF16"
            and spec["shape"] == [256, m, k],
            "Unexpected tensor",
        )
        f.seek(8 + n + lo + 2 * k * (where["expert"] * m + where["row"]))
        row = struct.unpack(f"<{k}H", f.read(k * 2))
    return [row[j] for j in where["columns"]]


def observe(raw, grids):
    a = scores(raw, grids)
    low, high, alt = a["tags"]
    ev.check(low != alt, "A reduction witness must change the selected table")
    diff = sum(
        grids[low][(a["first"] >> (4 * j)) & 7]
        != grids[alt][(a["tree_first"] >> (4 * j)) & 7]
        for j in range(8)
    )
    return {
        "input_sha256": hashlib.sha256(struct.pack("<8H", *raw)).hexdigest(),
        "result_sha256": ev.fingerprint(a),
        "tags": [low, high, alt],
        "changed": diff,
        "serial_gap": a["serial_fp32"][alt] - a["serial_fp32"][low],
        "tree_gap": a["tree_fp32"][low] - a["tree_fp32"][alt],
    }


def sites(cpu, b):
    rows = []
    for i, matrix in enumerate(cpu["matrices"]):
        c = matrix["bits"][str(b)]["counts"]
        found = [(int(k), r) for k, r in LOCATIONS[str(b)].get(str(i), {}).items()]
        ev.check(
            [g for g, _ in found] == matrix["bits"][str(b)]["locations"]
            and len(found) == c["reduction"]
            and sum(r["changed"] for _, r in found) == c["tree_values"]
            and sum(r["changed"] > 0 for _, r in found) == c["tree_groups"],
            "Incomplete reduction witnesses",
        )
        for g, result in found:
            where = positions(i, g)
            ev.check(
                all(matrix[k] == where[k] for k in ("layer", "side")), "Wrong weight"
            )
            rows.append({"matrix": i, "group": g, **where, **result})
    return rows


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


# Only replay widths for which the exhaustive CPU pass finds at least
# one different code when the eight errors are reduced as adjacent pairs.


def policy(bits, tree):
    if tree:
        ev.check(bool(LOCATIONS[str(bits)]), "No differences to replay")
        return {
            "bits": bits,
            "tag": "first",
            "symbol": "first",
            "reduction": "adjacent",
        }
    return {"bits": bits, "tag": "last", "symbol": "last", "invert": mask(bits)}


def widths(tree):
    return [b for b in (2, 3) if not tree or LOCATIONS[str(b)]]


def filename(bits, tree):
    return ("tree" if tree else "panel") + str(bits) + ".json"


def sample(cpu, bits, tree=False):
    row = cpu["sample"]["bits"][str(bits)]
    ev.check(
        row["first"] == qa.lane.fit.WORDS[str(bits)] and row["first"] != row["last"],
        "Wrong comparison sample",
    )
    ev.sha(row["last"])
    return row["first"] if tree else row["last"]


def compare_weights(d, base, cpu, bits, tree=False):
    tag = f"packed{bits}"
    old, new, evidence = base["matrices"], d["matrices"], cpu["matrices"]
    ev.check(
        len(evidence) == len(old) == len(new) == 80, "Incomplete weight comparison"
    )
    if tree:
        seen = {str(w["matrix"]) for w in sites(cpu, bits)}
        ev.check(
            seen == set(LOCATIONS[str(bits)]) and seen, "Missing balanced matrices"
        )
    for i, (left, right, check) in enumerate(zip(old, new, evidence, strict=True)):
        codes = check["bits"][str(bits)]
        ref = codes["tree"] if tree else codes["last"]
        if tree:
            ev.check(
                (codes["first"] != ref) == bool(codes["counts"]["reduction"]),
                "Unexpected balanced word",
            )
        ev.check(
            all(left[k] == right[k] == check[k] for k in ("layer", "side", "input"))
            and left["canonical"] == codes["first"]
            and right["canonical"] == ref,
            "CPU and GPU disagree about the selected code",
        )
        ev.check(
            (left["stores"][tag]["sha256"] != right["stores"][tag]["sha256"])
            == (codes["first"] != ref),
            "Unexpected compact code change",
        )
    ev.check(d["sample"] == sample(cpu, bits, tree), "Incorrect sample codes")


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


def report(d, inputs, git, bits, tree=False):
    refs, base, cpu = inputs
    ev.check(
        d["policy"] == policy(bits, tree)
        and d["control"] == base["verified"]
        and d["cpu"] == cpu["verified"],
        "Wrong order or baseline",
    )
    ev.check(d["probe"] == probe(refs[4], bits), "Changed assignment witnesses")
    ev.check(d["witnesses"] == sites(cpu, bits), "Reduction witnesses differ")
    conversion = qa.lane.checks(
        d,
        refs,
        git,
        bits,
        SOURCES,
        compact_only=True,
        expected_sample=sample(cpu, bits, tree),
    )
    same_code(d, base, git)
    compare_weights(d, base, cpu, bits, tree)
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
    p.add_argument("--tree", action="store_true")
    a = p.parse_args()
    out = {}
    for bits in widths(a.tree):
        r = ev.read(a.folder / filename(bits, a.tree))
        out[str(bits)] = report(r, read(a.inputs, bits, a.git), a.git, bits, a.tree)
        print(bits, out[str(bits)]["correct"], out[str(bits)]["differences"])
    path = a.folder / ("tree-summary.json" if a.tree else "summary.json")
    if a.write:
        path.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    ev.check(ev.read(path) == out, "Different tie comparison")


if __name__ == "__main__":
    main()
