"""Check each linked BF16 verifier against native generation and a fixed draft trace."""

import argparse
import json
from pathlib import Path
from statistics import median

import basalt_dense_check as dense
import evidence as ev
import retrieval_check
import search_check

speed = dense.speed
ROOT = dense.ROOT.parent / "linked-dense"
SOURCES = dense.SOURCES | {
    "linked_dense_run.py",
    "linked_dense_check.py",
    "vector_draft_run.py",
    "linked_dense_cli.py",
    "generate.py",
}
WIDTHS = (32, 64, 128)
CONTROL = "periodic128"
MODES = ("control", "carry32", "bf16", "head128", "paired")
CASES = dense.CASES


def policy():
    return dense.policy() | {
        "linked": list(MODES),
        "order": list(MODES + MODES[::-1]),
        "paired_limit": 6144,
    }


def calls(mode):
    ev.check(mode in MODES, "Unknown linked mode")
    if mode == "control":
        return {}
    spec = {}
    for w in WIDTHS:
        data = {"carry16": 30 * (w // 16 - 1)}
        if mode in ("head128", "paired") and w == 128:
            data["vocab12_d128"] = 1
        else:
            data["vocab12_d32"] = w // 32
        if mode != "carry32" and w == 128:
            data.update(bf16_query128=10, bf16_joint128=30, bf16_out128=40)
        else:
            data.update(panel_joint=30 * (w // 32), panel_query=10 * (w // 32))
        if mode == "paired":
            data["paired_qsa"] = 10 * (w // 16)
        spec[str(w)] = data
    return spec


def previous(folder, records, git):
    ref = ev.read(folder / "reference.json")
    mtp = ev.read(folder / "mtp.json")
    dense.validate(ref, ref, "reference", records, git)
    dense.validate(mtp, ref, "mtp", records, git)
    return ref, mtp


def dispatch(sched, events, n, start):
    """Reconstruct every 6144 decision including the first fallback graph."""
    history, cycles = sched["history"], sched["cycles"]
    ev.check(
        type(history) is list
        and type(cycles) is list
        and all(type(i) is int for i in cycles)
        and len(cycles) == events["periodic"]
        and ev.fingerprint([history, cycles]) == events["history"],
        "Changed speculation",
    )
    pos = start
    trace = []
    widths = {}
    wide = visits = 0
    for i, (proposed, checked, take, copied) in enumerate(history):
        ev.check(
            all(type(v) is int for v in (proposed, checked, take, copied))
            and 0 <= take <= checked <= proposed
            and 0 <= copied < checked,
            "Mismatched proposal or copied suffix",
        )
        w = checked + 1
        counts = widths.setdefault(str(w), [0, 0])
        counts[0] += 1
        counts[1] += take + 1
        if w in WIDTHS:
            wide += 1
            if pos + w <= 6144:
                trace.append(i)
                visits += 10 * (w // 16)
        pos += take + 1
    ev.check(
        widths == events["widths"] and pos - start in (n - 1, n - 2),
        "Changed endpoints",
    )
    return trace, {
        "paired": len(trace),
        "original": wide - len(trace),
        "pairs_calls": visits,
    }


def check_path(indices, expected):
    ev.check(
        type(indices) is list
        and all(type(i) is int for i in indices)
        and indices == expected,
        "Changed sequence of paired QSA graphs",
    )


def score(d, anchor):
    old = anchor["checked"][CONTROL]
    ev.check(set(d["checks"]) == set(MODES), "Missing proof")
    for name in MODES:
        item = d["checks"][name]
        ev.check(
            item["capture"] == calls(name) and item["events"] == old,
            "Different capture, raw result, cache or verifier",
        )
    usage = {}
    paths = {}
    ev.check(set(d["route"]) == set(CASES), "Missing path")
    for k in CASES:
        n = d["proof"][k]["tokens"]
        paths[k], usage[k] = dispatch(d["route"][k], old[k], n, speed.bench.LENGTHS[k])
        check_path(d["route"][k]["paired"], paths[k])
    ev.check(
        usage["struct"]["paired"] and usage["struct"]["original"],
        "Did not cross the attention boundary",
    )
    plan = [
        (mode, k)
        for j, mode in enumerate(policy()["order"])
        for k in (CASES if j < len(MODES) else CASES[::-1])
    ]
    samples = {mode: {k: [] for k in CASES} for mode in MODES}
    for (mode, k), row in zip(plan, d["runs"], strict=True):
        proof = d["proof"][k]
        ev.check(
            row["mode"] == mode
            and row["case"] == k
            and row["output"] == proof["output"]
            and row["cache"] == ev.fingerprint(proof["cache"])
            and all(
                row[key] == old[k][key] for key in ("history", "periodic", "widths")
            ),
            "Timed generation changed",
        )
        check_path(row["paired"], paths[k] if mode == "paired" else [])
        samples[mode][k].append(speed.rates(row, proof["tokens"], k))
    totals = {}
    for mode in MODES:
        for k, arr in samples[mode].items():
            samples[mode][k] = {
                field: {
                    "all": [x[field] for x in arr],
                    "median": median(x[field] for x in arr),
                }
                for field in arr[0]
            }
        totals[mode] = sum(samples[mode][k]["ms"]["median"] for k in CASES)
    return {"usage": usage, "timing": samples, "total_ms": totals}


def report(d, prior, records, git):
    ref, anchor = previous(prior, records, git)
    retrieval_check.provenance(d, ref, SOURCES, git, builds=search_check.BUILDS)
    ev.check(
        d["config"] == policy()
        and d["target"] == ref["target"]
        and d["fixtures"] == ref["fixtures"]
        and d["reference"] == ref["verified"]
        and d["prior"] == anchor["verified"]
        and d["storage"] == anchor["storage"]
        and d["proof"] == ref["proof"]
        and type(d["peak"]) is int
        and 0 < d["peak"] < 100 * 2**30
        and len({b["kernel"]["commit"] for b in d["build"].values()}) == 1,
        "Changed setup, input or native reference",
    )
    return {"counts": dense.proof(d["proof"])} | score(d, anchor)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=ROOT)
    p.add_argument("--prior", type=Path, default=dense.ROOT)
    p.add_argument("--records", type=Path, default=ev.OUT)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    out = report(ev.read(a.folder / "measure.json"), a.prior, a.records, a.git)
    path = a.folder / "summary.json"
    if a.write:
        path.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    ev.check(ev.read(path) == out, "Changed aggregate")
    print(out["counts"], out["usage"])
    for mode, row in out["timing"].items():
        print(mode, *[round(row[k]["wall_tps"]["median"], 3) for k in CASES])


if __name__ == "__main__":
    main()
