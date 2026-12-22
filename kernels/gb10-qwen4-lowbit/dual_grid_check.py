"""Verify constrained bank selection, unused panels and the full 84-way budget."""

import argparse
import hashlib
import re
import struct
from pathlib import Path

import evidence as ev
import matrix_grid_check as single
import stripe_grid_check as stripe
import summarize

check = ev.check
OUT = ev.OUT.parent / "dual-grid"
STEPS = (0, 1, 2, 4, 8, 16, 32, 48, 64, 96, 128, 160, 192, 224, 256, 320, 384, 448, 512)
MODES = tuple(
    f"{sign}-{bank}"
    for sign in ("walsh", "search")
    for bank in ("control", "pair", "half", "balanced", "rotate")
)
SOURCES = stripe.SOURCES | {
    "stripe_grid_check.py",
    "lane_order_check.py",
    "dual_grid.rs",
    "mask_search.rs",
    "dual_grid.py",
    "dual_grid_check.py",
}
WALSH = [sum((((p & j).bit_count() & 1) << j) for j in range(8)) for p in range(42)]


def banks(name, selected):
    family, policy = name.split("-")
    check(name in MODES, "Unknown sign or bank layout")
    patterns = [m for m in range(0, 256, 2) if m.bit_count() == 4]
    bank = {
        "control": [0] * 42,
        "pair": [170] * 42,
        "half": [240] * 42,
        "rotate": [WALSH[(i * 5 + i // 8 + 1) % 7 + 1] for i in range(42)],
        "balanced": [patterns[(i * 23 + 1) % len(patterns)] for i in range(42)],
    }[policy]
    return [WALSH if family == "walsh" else selected, bank]


def moves(search, control):
    trace = search["trace"]
    check(2 <= len(trace) <= 5 and trace[0]["fit"] > 0, "Missing search")
    state = WALSH.copy()
    for i, x in enumerate(trace):
        changes = x["updates"]
        check(
            x["round"] == i
            and type(x["round"]) is int
            and all(ev.finite(v) and 0 < v < 1 for v in (x["fit"], x["screen"]))
            and not (i == 0 and changes),
            "Invalid round",
        )
        if i:
            check(
                x["fit"] <= trace[i - 1]["fit"] and (changes or i + 1 == len(trace)),
                "Invalid descent",
            )
        prev = -1
        for p, a, b, first, second in changes:
            check(
                type(p) is int
                and prev < p < 42
                and a == state[p]
                and type(a) is int
                and type(b) is int
                and b in range(0, 256, 2)
                and a != b
                and all(ev.finite(v) for v in (first, second))
                and second > first >= 0,
                "Invalid coordinate change",
            )
            prev = p
            state[p] = b
        check(
            state == x["masks"] and all(type(m) is int for m in x["masks"]),
            "Different signs",
        )
    check(len(trace) == 5 or not trace[-1]["updates"], "Search stopped early")
    # These are pooled, FP32-rounded scores. The published real-error
    # reference uses FP64 subtraction and summation, so test a tight bound.
    base = control["sets"][control["winner"]]
    reference = next(v for v in base["trace"] if v[0] == base["step"])
    check(
        abs(trace[0]["fit"] - reference[2]) < 1e-8
        and abs(trace[0]["screen"] - reference[4]) < 1e-8,
        "Different starting assignment",
    )
    winner = min(range(len(trace)), key=lambda j: trace[j]["screen"])
    check(
        search["selected"] == winner and type(search["selected"]) is int,
        "Wrong sign selection",
    )
    return trace[winner]["masks"]


def levels(rows):
    check(len(rows) == 42, "Expected 42 mirrored pairs")
    raw = bytearray()
    for pair in rows:
        check(
            len(pair) == 8 and all(type(v) is int and 0 <= v <= 65535 for v in pair),
            "Expected two banks",
        )
        for bank in (pair[:4], pair[4:]):
            values = [stripe.bf16(v) for v in bank]
            check(
                all(abs(v) <= 8 for v in values) and values == sorted(set(values)),
                "Unsorted levels",
            )
        raw.extend(struct.pack("<8H", *pair))
    return bytes(raw)


def table(data, i):
    return bytes(data["sign"] + data["bank"]) + levels(data["levels"][i])


def select(sets):
    check(set(sets) == set(MODES), "Incomplete ablation")
    choices = []
    for name, entry in sets.items():
        trace = entry["trace"]
        for i, v in zip(STEPS, trace, strict=True):
            check(
                len(v) == 5
                and type(v[0]) is int
                and i == v[0]
                and all(ev.finite(x) and 0 < x < 1 for x in v[1:]),
                "Invalid trace",
            )
        step, _, _, score, _ = min(trace, key=lambda v: (v[3], v[0]))
        check(type(entry["step"]) is int and entry["step"] == step, "Changed step")
        ev.sha(entry["digest"])
        choices.append((score, step, name))
    for family in ("walsh", "search"):
        ref = sets[family + "-control"]["trace"][0]
        check(
            all(
                x["trace"][0] == ref
                for name, x in sets.items()
                if name.startswith(family + "-")
            ),
            "Different bank initialization",
        )
    return min(choices)[-1]


def samples(data, control):
    check(
        data["scalar_groups"] == {"third": 640, "last": 640},
        "Missing independent endpoints",
    )
    chosen = moves(data["search"], control)
    sets = data["sets"]
    winner = select(sets)
    check(
        winner == data["winner"] and len(data["levels"]) == 80, "Changed bank selection"
    )
    sign, bank = banks(winner, chosen)
    check(
        [data["sign"], data["bank"]] == [sign, bank]
        and all(type(q) is int for q in data["sign"] + data["bank"]),
        "Bad pattern",
    )
    content = bytes(sign + bank) + b"".join(levels(g) for g in data["levels"])
    check(
        hashlib.sha256(content).hexdigest() == sets[winner]["digest"],
        "Different selected table",
    )
    results = {}
    for split in single.SPLITS:
        old = control["sets"][control["winner"]][split]
        shared = sets["walsh-control"][split]
        paired = sets[winner.split("-")[0] + "-control"][split]
        selected = sets[winner][split]
        results[split] = {
            "vs_matrix": {
                name: single.trial(old, row[split]) for name, row in sets.items()
            },
            "vs_walsh": single.trial(shared, selected),
            "vs_same_signs": single.trial(paired, selected),
        }
    return results


def inputs(root, git):
    control = single.verify(root / "matrix-grid", root, git)[0]
    previous, stats = stripe.verify(root / "stripe-grid", root, git)
    check(previous["parent"] == control["verified"], "Mismatched grid")
    return control, previous, stats


def full(data, references):
    control, previous, stats = references
    merged = data["rows"]
    check(len(merged) == len(previous["rows"]) == 80, "Incomplete expert conversion")
    old = []
    new = []
    for j, (row, prior) in enumerate(zip(merged, previous["rows"], strict=True)):
        check(
            all(
                row[k] == prior[k]
                for k in ("layer", "side", "input", "energy", "scales")
            ),
            "Source weights or scales changed",
        )
        check(set(row["candidates"]) == {"dual"}, "Wrong scheme")
        after = row["candidates"]["dual"]
        check(
            ev.finite(after["loss"]) and 0 < after["loss"] < row["energy"],
            "Wrong reconstruction error",
        )
        ev.sha(after["words"])
        old.append(
            prior["candidates"]["stripe"]["loss"] / control["matrices"][j]["energy"]
        )
        new.append(after["loss"] / control["matrices"][j]["energy"])
    check(
        len({r["candidates"]["dual"]["words"] for r in merged}) == 80, "Repeated matrix"
    )
    # Each pair keeps 8 BF16 levels (16 bytes) and two 8-byte masks.
    # The unused low bits of a sign byte can carry the bank selection.
    used = 42 * 32
    check(
        used <= 2048
        and len(data["bank"]) == 42
        and stats["bytes"] <= stripe.score.BUDGET,
        "Over budget",
    )
    return {
        "error": single.compare(old, new),
        "bytes": stats["bytes"],
        "bpw": stats["bpw"],
        "used_table_bytes": used,
        "reserved_table_bytes": 2048,
        "stripes": stripe.BYTES,
    }


def audit(d, references, git):
    control, previous, _ = references
    check(
        d["model"] == ev.REVISION
        and d["inputs"] == control["inputs"]
        and d["parents"] == [control["verified"], previous["verified"]]
        and d["verified"]
        == ev.fingerprint({k: v for k, v in d.items() if k != "verified"})
        and re.fullmatch("[a-f0-9]{40}", d["revision"])
        and set(d["source"]) == SOURCES,
        "Wrong model, inputs or sources",
    )
    for name, digest in d["source"].items():
        ev.sha(digest)
        if git:
            check(
                summarize.historical(d["revision"], ev.HERE / name) == digest,
                "Changed conversion source",
            )
    return {
        "winner": d["winner"],
        "samples": samples(d, control),
        "full": full(d, references),
    }


def verify(folder, root, git):
    d = ev.read(folder / "fit.json")
    result = audit(d, inputs(root, git), git)
    check(ev.read(folder / "summary.json") == result, "Wrong summary")
    return d, result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", nargs="?", type=Path, default=OUT)
    p.add_argument("--inputs", type=Path, default=ev.OUT.parent)
    p.add_argument("--git", action="store_true")
    a = p.parse_args()
    _, result = verify(a.folder, a.inputs, a.git)
    print(result["winner"], result["full"])
