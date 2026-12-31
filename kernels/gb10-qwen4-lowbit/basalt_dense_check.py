"""Check unscreened BF16 generation against the native decoder on Basalt prompts."""

import argparse
import json
from pathlib import Path
from statistics import median

import basalt_speed_check as speed
import context_check as ctx
import evidence as ev
import retrieval_check
import search_check

bench = speed.bench
ROOT = speed.ROOT.parent / "basalt-dense"
SOURCES = speed.SOURCES | ctx.SOURCES | {"basalt_dense_run.py", "basalt_dense_check.py"}
PHASES = ("reference", "scalar", "mtp")
MODES = ("reference", *speed.MODES)
CASES = bench.PROMPTS


def policy():
    shared = speed.policy()
    settings = ctx.common.settings(ctx.DENSE, "rust") | {"screen_head": False}
    settings.pop("screen_bits", None)
    return {
        "profile": ctx.DENSE,
        "temperature": 0,
        "capacity": shared["capacity"],
        "settings": settings,
        "bits": [8, 4],
        "window": 16,
        "draft": shared["draft"] | {"attn_tile": 32},
        "prompts": list(CASES),
        "modes": list(MODES),
    }


def order(phase):
    ev.check(phase in PHASES, "Unknown phase")
    if phase != "mtp":
        return [(phase, k) for k in CASES]
    return [(mode, k) for mode, k in speed.order(False) if k in CASES]


def evidence(records):
    base = ev.read(records / "reference.json")
    ev.validate(base, base)
    return base


def proof(results):
    ev.check(set(results) == set(CASES), "Missing task")
    nt = cache = 0
    for k, work in results.items():
        cache += speed.work(k, work)
        nt += work["tokens"]
    return {"tokens": nt, "logits": nt * ev.V, "cache": cache}


def timings(d, ref, phase):
    methods = speed.MTP if phase == "mtp" else (phase,)
    ev.check(set(d["checked"]) == set(methods), "Different modes")
    gold = ref["proof"]
    values = {name: {k: [] for k in CASES} for name in methods}
    for name in methods:
        cases = d["checked"][name]
        ev.check(set(cases) == set(CASES), "Missing verification")
        for k, check in cases.items():
            ev.check(check["proof"] == ev.fingerprint(gold[k]), "Changed raw proof")
            if name == "reference":
                ev.check(
                    check["scores"] == gold[k]["logits"], "Different processed scores"
                )
            else:
                speed.events(check, name, gold[k]["tokens"])
    for row, (name, k) in zip(d["runs"], order(phase), strict=True):
        item = d["checked"][name][k]
        ev.check(
            row["case"] == k
            and row["mode"] == name
            and row["output"] == gold[k]["output"]
            and row["cache"] == ev.fingerprint(gold[k]["cache"]),
            "Timed execution changed",
        )
        if name != "reference":
            ev.check(
                all(item[p] == row[p] for p in ("history", "periodic", "widths")),
                "Changed proposal path",
            )
        values[name][k].append(speed.rates(row, gold[k]["tokens"], k))
    for cases in values.values():
        for k, samples in cases.items():
            cases[k] = {
                metric: {
                    "all": [x[metric] for x in samples],
                    "median": median(x[metric] for x in samples),
                }
                for metric in samples[0]
            }
    return values


def validate(d, ref, phase, records, git):
    base = evidence(records)
    retrieval_check.provenance(d, base, SOURCES, git, builds=search_check.BUILDS)
    ev.check(
        d["config"] == policy()
        and d["target"] == ev.fingerprint(base["traces"])
        and ev.fingerprint(d["fixtures"]) == speed.FIXTURE
        and d["phase"] == phase
        and d["proof"] == ref["proof"]
        and d["reference"] == (None if phase == "reference" else ref["verified"])
        and d["storage"]
        == ctx.storage(ctx.REFERENCE if phase == "reference" else ctx.DENSE)
        and d["build"] == ref["build"]
        and len({b["kernel"]["commit"] for b in d["build"].values()}) == 1
        and type(d["peak"]) is int
        and 0 < d["peak"] < 100 * 2**30,
        "Different target or launch",
    )
    return {"counts": proof(d["proof"]), "timing": timings(d, ref, phase)}


def report(folder, records, git):
    ref = ev.read(folder / "reference.json")
    timing = {}
    for phase in PHASES:
        d = ref if phase == "reference" else ev.read(folder / (phase + ".json"))
        timing.update(validate(d, ref, phase, records, git)["timing"])
    last = MODES[-1]
    gain = {}
    for name in MODES[:-1]:
        gain[name] = {}
        for k in CASES:
            row = gain[name][k] = {}
            for field in ("decode_tps", "wall_tps"):
                a = timing[name][k][field]
                b = timing[last][k][field]
                row[field] = b["median"] / a["median"]
                if len(a["all"]) == len(b["all"]):
                    row[field + "_pairs"] = [
                        y / x for x, y in zip(a["all"], b["all"], strict=True)
                    ]
    return {"counts": proof(ref["proof"]), "timing": timing, "speedup": gain}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=ROOT)
    p.add_argument("--records", type=Path, default=ev.OUT)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    d = report(a.folder, a.records, a.git)
    path = a.folder / "summary.json"
    if a.write:
        path.write_text(json.dumps(d, indent=2, allow_nan=False) + "\n")
    ev.check(ev.read(path) == d, "Changed comparison")
    print(d["counts"])
    for mode, group in d["timing"].items():
        print(mode, *[round(group[k]["decode_tps"]["median"], 2) for k in CASES])


if __name__ == "__main__":
    main()
