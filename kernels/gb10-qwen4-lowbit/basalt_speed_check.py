"""Verify matching C1 W3 target work across public Qwen4 fixtures."""

import argparse
import json
from pathlib import Path
from statistics import median

import adaptive_window_check as adaptive
import basalt_fixtures as bench
import basalt_quality_check as quality
import evidence as ev
import retrieval_check
import search_check

PROFILE = "ring-mid"
MODES = ("scalar", "series16", "series128", "periodic128")
MTP = MODES[1:]
ROOT = ev.OUT.parent / "basalt-speed"
SOURCES = (
    adaptive.SOURCES
    | quality.SOURCES
    | {"basalt_fixtures.py", "basalt_speed_run.py", "basalt_speed_check.py"}
)
FIXTURE = "5e8ab7b6e45296efa0ebab0c9bbec7bff5e39efdcbe2fd991e25d1f5e9081e88"


def policy():
    return {
        "profile": PROFILE,
        "capacity": 32768,
        "temperature": 0,
        "seed": 741,
        "modes": list(MODES),
        "draft": {
            "depth": 7,
            "adaptive": True,
            "wide_suffix": True,
            "double_suffix": True,
            "quad_suffix": True,
            "octet_suffix": True,
            "rust_shortlist": True,
            "expert_tile": 32,
            "attn_tile": 32,
            "rust_mixer": True,
        },
        "bits": [8, 4],
        "settings": adaptive.policy("long", mixer=True)["settings"],
        "window": 16,
        "gate_mixer": list(MTP[1:]),
    }


def order(scalar):
    if scalar:
        return [(MODES[0], k) for k in bench.CASES]
    # Three balanced rounds. No prefix sharing between methods.
    return [
        (method, case)
        for j, pp in enumerate(bench.PREFILL)
        for method in MTP[j:] + MTP[:j]
        for case in (*bench.PROMPTS, pp)
    ]


def structure(result):
    n, good, closed, full = (
        result[k] for k in ("objects", "matching", "closed", "complete")
    )
    ev.check(
        type(n) is int
        and type(good) is int
        and 0 <= good <= n <= bench.LIMITS["struct"]
        and type(closed) is bool
        and full is (closed and good == n == 200),
        "Incorrect JSON scoring",
    )


def work(k, row):
    n = row["tokens"]
    ev.check(
        type(n) is int
        and 2 <= n <= bench.LIMITS[k]
        and type(row["eos"]) is bool
        and (row["eos"] or n == bench.LIMITS[k]),
        "Short or invalid output",
    )
    ev.sha(row["output"])
    ev.sha(row["logits"])
    if k == "struct":
        structure(row["structured"])
    else:
        ev.check("structured" not in row, "Unexpected JSON")
    return ev.cache_size(row["cache"], n + bench.LENGTHS[k] - 1)


def events(data, mode, n):
    ev.sha(data["history"])
    cycles = data["periodic"]
    counts = data["widths"]
    ev.check(
        type(cycles) is int and 0 <= cycles and (not cycles or mode == "periodic128"),
        "Unexpected cyclic proposals",
    )
    steps = total = long = 0
    widths = [*range(2, 9), 16]
    if mode in MTP[1:]:
        widths += [32, 64, 128]
    for size, pair in counts.items():
        blocks, taken = pair
        ev.check(
            size in {str(x) for x in widths}
            and type(blocks) is int
            and type(taken) is int
            and 0 < blocks <= taken <= blocks * int(size),
            "Wrong verified prefix",
        )
        steps += blocks
        total += taken
        if int(size) >= 16:
            long += blocks
    ev.check(
        cycles <= long
        and (
            (mode == "scalar" and not counts)
            or (mode != "scalar" and n - 2 <= total <= n - 1)
        ),
        "Missing accepted tokens",
    )
    return steps


def rates(row, n, k):
    first, last, total = [row[x] for x in ("first_ns", "last_ns", "total_ns")]
    ev.check(
        all(type(t) is int for t in (first, last, total)) and 0 < first < last <= total,
        "Bad clocks",
    )
    return {
        "first_ms": first / 1e6,
        "to_first_tps": bench.LENGTHS[k] * 1e9 / first,
        "decode_tps": (n - 1) * 1e9 / (total - first),
        "wall_tps": n * 1e9 / total,
        "ms": total / 1e6,
    }


def validate(data, reference, inputs, git, scalar):
    ref, source, _ = quality.target(inputs, PROFILE, git)
    retrieval_check.provenance(data, ref, SOURCES, git, builds=search_check.BUILDS)
    ev.check(
        data["config"] == policy()
        and data["source"] == source
        and ev.fingerprint(data["fixtures"]) == FIXTURE
        and data["scalar"] is scalar
        and 0 < data["peak"] < 100 * 2**30
        and len({v["kernel"]["commit"] for v in data["build"].values()}) == 1,
        "Wrong model, configuration or fixtures",
    )
    methods = MODES[:1] if scalar else MTP
    ev.check(data["verified_cases"].keys() == set(methods), "Missing method")
    gold = reference["proof"]
    ev.check(
        gold.keys() == set(bench.CASES)
        and gold == data["proof"]
        and data["build"] == reference["build"],
        "Changed output, logits, cache or build",
    )
    if not scalar:
        ev.check(data["anchor"] == reference["verified"], "Changed scalar proof")
    cache = sum(work(k, v) for k, v in gold.items())
    nt = sum(v["tokens"] for v in gold.values())
    for name in methods:
        trials = data["verified_cases"][name]
        ev.check(trials.keys() == gold.keys(), "Missing proof")
        for k, trial in trials.items():
            ev.check(trial["proof"] == ev.fingerprint(gold[k]), "Changed target work")
            events(trial, name, gold[k]["tokens"])
            expected = (
                {"prompt_mix32": 81} if name in MTP[1:] and k in bench.PREFILL else {}
            )
            ev.check(trial["mixer"] == expected, "Wrong prefill path")
    values = {
        method: {name: [] for name in (*bench.PROMPTS, "prefill")} for method in methods
    }
    for row, (name, k) in zip(data["runs"], order(scalar), strict=True):
        trial = data["verified_cases"][name][k]
        ev.check(
            row["case"] == k
            and row["mode"] == name
            and row["output"] == gold[k]["output"]
            and row["cache"] == ev.fingerprint(gold[k]["cache"])
            and all(
                row[key] == trial[key]
                for key in ("history", "widths", "mixer", "periodic")
            ),
            "Changed timed execution",
        )
        v = rates(row, gold[k]["tokens"], k)
        values[name][k if k in bench.PROMPTS else "prefill"].append(v)
    for group in values.values():
        for key, rows in group.items():
            group[key] = {
                k: {"median": median(r[k] for r in rows), "all": [r[k] for r in rows]}
                for k in rows[0]
            }
    return {
        "counts": {"tokens": nt, "logits": nt * ev.V, "cache": cache},
        "timing": values,
    }


def report(scalar, mtp, inputs, git):
    a = validate(scalar, scalar, inputs, git, True)
    b = validate(mtp, scalar, inputs, git, False)
    ev.check(a["counts"] == b["counts"], "Incomplete comparison")
    timing = a["timing"] | b["timing"]
    result = {"counts": a["counts"], "timing": timing, "speedup": {}}
    for prior in MODES[:-1]:
        gains = {}
        for k in timing[prior]:
            metric = "to_first_tps" if k == "prefill" else "decode_tps"
            x = timing[prior][k][metric]
            y = timing[MODES[-1]][k][metric]
            gains[k] = {"median_ratio": y["median"] / x["median"]}
            if len(x["all"]) == len(y["all"]):
                gains[k]["pairs"] = [
                    q / p for p, q in zip(x["all"], y["all"], strict=True)
                ]
        result["speedup"][prior] = gains
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=ROOT)
    p.add_argument("--inputs", type=Path, default=ROOT.parent)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    p.add_argument("--scalar", action="store_true")
    a = p.parse_args()
    base = ev.read(a.folder / "scalar.json")
    if a.scalar:
        print(validate(base, base, a.inputs, a.git, True)["counts"])
        return
    result = report(base, ev.read(a.folder / "mtp.json"), a.inputs, a.git)
    path = a.folder / "summary.json"
    if a.write:
        path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    ev.check(result == ev.read(path), "Invalid speed summary")
    print(result["counts"], result["speedup"])


if __name__ == "__main__":
    main()
