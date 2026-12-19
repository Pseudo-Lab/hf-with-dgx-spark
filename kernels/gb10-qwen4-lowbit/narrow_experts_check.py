"""Verify narrow W3 draft blocks against the pinned full-vocabulary Basalt controls."""

import argparse
import json
from pathlib import Path

import basalt_speed_check as base
import evidence as ev
import linked_int8_check as prior
import retrieval_check
import search_check

OUT = base.ROOT.parent / "narrow-experts"
SOURCES = prior.SOURCES | {"narrow_experts_run.py", "narrow_experts_check.py"}
CASES = ("conv", "prose")
REPLAY = "periodic128"
WIDTHS = tuple(range(2, 9))
MODES = ("original", "vectors", "narrow")
ORDER = (0, 1, 2, 2, 1, 0, 1, 0, 2, 2, 0, 1)


FACTORIAL = ("original", "narrow", "int8", "joint")
# Williams design: every arm at each rank and each distinct ordered
# predecessor/successor pair once inside the four rows.
BALANCED = (0, 1, 3, 2, 1, 2, 0, 3, 2, 3, 1, 0, 3, 0, 2, 1)
Q_BYTES = 10 * 8192 * (2048 + 2 * 16)


def arms(attention):
    return FACTORIAL if attention else MODES


def schedule(attention=False):
    order = BALANCED if attention else ORDER
    return [
        (arms(attention)[m], k)
        for i, m in enumerate(order)
        for k in CASES[:: 1 if i % 2 == 0 else -1]
    ]


def policy(attention=False):
    return ({"query_bytes": Q_BYTES} if attention else {}) | {
        "replay": REPLAY,
        "target": base.policy(),
        "schedule": [list(r) for r in schedule(attention)],
        "widths": list(WIDTHS),
    }


def capture(mode, width, attention=False):
    ev.check(
        mode in arms(attention) and type(width) is int and width in WIDTHS,
        "Invalid capture",
    )
    if attention:
        other = capture("narrow" if mode in ("narrow", "joint") else "original", width)
        if mode in ("int8", "joint"):
            return other | {
                f"z_nq_2048_{width}": 30,
                f"nq_2048_{width}": 10,
                f"nq_4096_{width}": 40,
            }
        pad = width + width % 2
        return other | {f"z_sq_2048_{pad}": 30, f"sq_4096_{pad}": 40}
    if mode == "original":
        return {"w3_up": 40, "w3_down": 40}
    if mode == "vectors":
        return {"gather_vectors": 40, "w3_vectors_up": 40, "w3_vectors_down": 40}
    return {"gather_vectors": 40, "w3_narrow_up": 40, "w3_narrow_down": 40}


def equal(row, key, gold, event):
    ev.check(
        row["output"] == gold["output"]
        and row["cache"] == ev.fingerprint(gold["cache"])
        and all(
            ev.fingerprint(row[t]) == ev.fingerprint(event[t])
            for t in ("mixer", "history", "periodic", "widths")
        ),
        "Changed output, state or trial history",
    )
    return base.rates(row, gold["tokens"], key)


def aggregate(rows, results, events, attention=False):
    modes = arms(attention)
    groups = {m: {k: [] for k in CASES} for m in modes}
    for row, (mode, k) in zip(rows, schedule(attention), strict=True):
        ev.check((row["mode"], row["case"]) == (mode, k), "Changed trial order")
        item = equal(row, k, results[k], events[k])
        groups[mode][k].append(item)
    timed = {}
    for m, batches in groups.items():
        timed[m] = {}
        for key in (*CASES, "pooled"):
            cases = CASES if key == "pooled" else (key,)
            count = sum(results[k]["tokens"] for k in cases)
            times = [
                sum(v["ms"] for v in run)
                for run in zip(*(batches[k] for k in cases), strict=True)
            ]
            wait = [
                sum(v["first_ms"] for v in run)
                for run in zip(*(batches[k] for k in cases), strict=True)
            ]
            outputs = count * len(times)
            total = sum(times)
            timed[m][key] = {
                "tokens": count,
                "ms": times,
                "mean_first_ms": sum(wait) / (len(times) * len(cases)),
                "wall_tps": 1000 * outputs / total,
                "decode_tps": 1000
                * (outputs - len(times) * len(cases))
                / (total - sum(wait)),
            }
    contrasts = {}
    for m in modes[:-1]:
        gains = {}
        for key, x in timed[m].items():
            y = timed[modes[-1]][key]
            gains[key] = {
                "wall": y["wall_tps"] / x["wall_tps"],
                "decode": y["decode_tps"] / x["decode_tps"],
                "pairs": [a / b for a, b in zip(x["ms"], y["ms"], strict=True)],
            }
        contrasts[m] = gains
    return {"timing": timed, "contrasts": contrasts}


def controls(mtp):
    return (
        {k: mtp["proof"][k] for k in CASES},
        {k: mtp["verified_cases"][REPLAY][k] for k in CASES},
    )


def report(data, inputs, git, *, attention=False):
    modes = arms(attention)
    _, mtp = prior.control(inputs, git)
    reference, source, _ = base.quality.target(inputs, base.PROFILE, git)
    retrieval_check.provenance(
        data, reference, SOURCES, git, builds=search_check.BUILDS
    )
    proof, events = controls(mtp)
    ev.check(
        data["source"] == source
        and data["anchor"] == mtp["verified"]
        and data["config"] == policy(attention)
        and data["fixtures"] == mtp["fixtures"]
        and type(data["peak"]) is int
        and 0 < data["peak"] < 100 * 2**30
        and len({v["kernel"]["commit"] for v in data["build"].values()}) == 1,
        "Different target or unverified build",
    )
    ev.check(set(data["checks"]) == set(modes), "Missing verifier")
    for mode in modes:
        check = data["checks"][mode]
        expected = {
            "capture": {str(n): capture(mode, n, attention) for n in WIDTHS},
            "proof": proof,
            "events": events,
        }
        ev.check(
            ev.fingerprint(check) == ev.fingerprint(expected),
            "Changed capture, scores or verification trace",
        )
    counts = {"tokens": 0, "cache": 0, "blocks": 0, "by_width": {}}
    for k, gold in proof.items():
        base.work(k, gold)
        n = gold["tokens"]
        counts["tokens"] += n
        counts["cache"] += ev.cache_size(gold["cache"], base.bench.LENGTHS[k] + n - 1)
        event = events[k]
        ev.check(
            set(event["widths"]) == set(map(str, WIDTHS))
            and not event["periodic"]
            and event["proof"] == ev.fingerprint(gold),
            "Expected the same seven widths",
        )
        for w, (blocks, generated) in event["widths"].items():
            entry = counts["by_width"].setdefault(w, [0, 0])
            entry[0] += blocks
            entry[1] += generated
            counts["blocks"] += blocks
    counts["logits"] = counts["tokens"] * ev.V
    return {"counts": counts} | aggregate(data["runs"], proof, events, attention)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=OUT)
    p.add_argument("--inputs", type=Path, default=OUT.parent)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    p.add_argument(
        "--attention",
        action="store_true",
        help="Audit the four-arm W3/INT8 study in the given folder.",
    )
    a = p.parse_args()
    result = report(
        ev.read(a.folder / "measure.json"), a.inputs, a.git, attention=a.attention
    )
    target = a.folder / "summary.json"
    if a.write:
        with target.open("x") as f:
            json.dump(result, f, indent=2, allow_nan=False)
    ev.check(ev.read(target) == result, "Different timing summary")
    print(result["counts"])
    for tag in arms(a.attention):
        print(tag, result["timing"][tag]["pooled"])
