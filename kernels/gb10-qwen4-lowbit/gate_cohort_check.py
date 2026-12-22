"""Validate per-layer coefficient bytes and latency against the mixed-prompt W3/BF16 cohort."""

import argparse
import json
from pathlib import Path
from statistics import median

import evidence as ev
import ragged_cohort_check as previous
import retrieval_check
import search_check
from evidence import check

OUT = previous.OUT.with_name("gate-cohort")
SOURCE = previous.SOURCE | {"gate_cohort_check.py", "gate_cohort_run.py"}
PATHS = ("native", "gate", "rates", "decay")
MODES = tuple(k + str(n) for n in (4, 8) for k in PATHS)
PHASES = ("prefill", "gates")
PROFILES = previous.http.PROFILES


# Only the opt-in --w3-gate CLI changed between the peer control and
# these runs. Neither experiment calls the CLI or selects that flag.
GENERATE = (
    "3e2a3c952903417ac12d8e26f055b936c28626f2fcc62ac6f214b29c1bb4019d",
    "7abaedf469e8174eb2cd1a455e881664b9d5b754241f9e9ba66cb9e7a090e53d",
)


def check_sources(new, prior):
    check(set(prior) == previous.SOURCE and set(new) == SOURCE, "Missing cohort source")
    check(
        (prior["generate.py"], new["generate.py"]) == GENERATE,
        "Unexpected CLI revisions",
    )
    for key, value in prior.items():
        if key != "generate.py":
            check(new[key] == value, "Different prompt source " + key)


def reference(root, profile, git):
    old = previous.reference(root, profile, git)
    record = ev.read(root / "ragged-cohort" / (profile + ".json"))
    check(
        previous.audit(record, old, git)
        == ev.read(root / "ragged-cohort" / "summary.json")[profile],
        "Changed independent control",
    )
    # The loader also needs the digest of the W3 file. Keep it separate
    # from the prior mixed-prompt report and its signed-off fields.
    return {
        "weights": old["weights"],
        "prior": record,
        **{k: record[k] for k in ("config", "graph", "verified", "serial")},
    }


def plan(profile, mode):
    check(mode in MODES and profile in PROFILES, "Invalid coefficient timing")
    prefix = "" if profile == previous.http.slots.W3 else "bf16-"
    key = mode[:-1]
    return int(mode[-1]), prefix + "flat", None if key == "native" else key


def jobs(mode):
    count = 30 * 8 // int(mode[-1])
    calls = previous.jobs("ragged" + mode[-1])
    calls["prompt_flat"] = calls.pop("prompt_rows")
    if not mode.startswith("native"):
        calls["prompt_" + mode[:-1]] = count
    return calls


def proof(data, mode, idx, controls):
    width = int(mode[-1])
    ns = [previous.REQUESTS[k][0] for k in previous.http.keys(idx)]
    live = [
        (layer, sum(ns[k : k + width]))
        for k in range(0, 8, width)
        for layer in range(40)
        if layer % 4 != 3
    ]
    check(len(data) == len(live), "Missing coefficient pairs")
    for row, (layer, n) in zip(data, live, strict=True):
        check(
            set(row) == {"layer", "tokens", "decay", "beta"}
            and type(row["layer"]) is int
            and row["layer"] == layer
            and type(row["tokens"]) is int
            and row["tokens"] == n,
            "Changed coefficient geometry",
        )
        for k in ("decay", "beta"):
            ev.sha(row[k])
    check(data == controls.setdefault((width, idx), data), "Changed layer coefficients")


def table_bytes(key):
    return (
        ({"rates": 65536, "decay": 10240}[key] * 32 * 30 * 4 + 131072)
        if key in ("rates", "decay")
        else 0
    )


def order():
    # A balanced four-treatment crossover, repeated for each request order.
    # Rotate the first treatment and alternate which width starts each pass.
    rows = []
    for i in range(8):
        for idx in (i % 2, 1 - i % 2):
            for width in (4, 8) if (i + idx) % 2 == 0 else (8, 4):
                for j in (0, 1, 3, 2):
                    rows.append((PATHS[(i + j + idx) % 4] + str(width), idx))
    return rows


def times(trials, phase):
    check(
        phase in PHASES and len(trials) == len(order()),
        "Incomplete prompt measurements",
    )
    groups = {m: [] for m in MODES}
    for row, (mode, idx) in zip(trials, order(), strict=True):
        check(
            row["mode"] == mode and type(row["order"]) is int and row["order"] == idx,
            "Trial order changed",
        )
        if phase == "prefill":
            check(
                set(row) == {"mode", "order", "ns"}
                and type(row["ns"]) is int
                and 0 < row["ns"] < 60 * 10**9,
                "Bad wall clock",
            )
            ms = row["ns"] / 1e6
        else:
            values = row["ms"]
            check(
                set(row) == {"mode", "order", "ms"}
                and len(values) == 30 * 8 // int(mode[-1])
                and all(ev.finite(x) and 0 < x < 2000 for x in values),
                "Wrong DeltaNet clocks",
            )
            ms = sum(values)
        groups[mode].append(ms)
    out = {}
    for width in ("4", "8"):
        base = groups["native" + width]
        out[width] = {}
        for key in PATHS:
            current = groups[key + width]
            ratios = [x / y for x, y in zip(base, current, strict=True)]
            out[width][key] = {
                "ms": median(current),
                "ratios": ratios,
                "wins": sum(x > 1 for x in ratios),
                "pairs": len(ratios),
                "median_speed": median(ratios),
                "pooled_speed": sum(base) / sum(current),
            }
    return out


def audit(d, parent, git):
    old = parent["prior"]
    retrieval_check.provenance(d, old, SOURCE, git, builds=search_check.BUILDS)
    check_sources(d["sources"], old["sources"])
    check(
        d["profile"] == old["profile"]
        and d["parent"] == old["verified"]
        and d["config"] == old["config"]
        and d["graph"] == old["graph"]
        and ev.fingerprint(d["serial"]) == ev.fingerprint(old["serial"])
        and not d["requests"]
        and type(d["peak"]) is int
        and 0 < d["peak"] < 95 << 30
        and len({v["kernel"]["commit"] for v in d["build"].values()}) == 1,
        "Unexpected prompt control",
    )
    anchors = {}
    controls = previous.verify_checks(old)
    check(len(d["checked"]) == 2 * len(MODES), "Missing output comparisons")
    for row, (mode, idx) in zip(
        d["checked"], ((m, i) for m in MODES for i in (0, 1)), strict=True
    ):
        expected = controls["runs"][idx]
        proof(row["coefficients"], mode, idx, anchors)
        check(
            type(row["table_bytes"]) is int
            and row["table_bytes"] == table_bytes(mode[:-1]),
            "Wrong lookup budget",
        )
        check(
            row["mode"] == mode
            and type(row["order"]) is int
            and row["order"] == idx
            and row["proof"] == ev.fingerprint(expected)
            and row["commits"] == expected["commits"]
            and row["calls"] == jobs(mode)
            and all(type(x) is int for x in row["calls"].values()),
            "Changed routing or generation",
        )
    return {
        "parent": d["parent"],
        "record": d["verified"],
        "tokens_per_mode": 2 * 8 * previous.N,
        "logits_per_mode": 2 * 8 * previous.N * ev.V,
        "each_coefficient": 2 * 30 * 32 * sum(v[0] for v in previous.REQUESTS.values()),
        "tables": {k: table_bytes(k) for k in PATHS},
        **{p: times(d[p], p) for p in PHASES},
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=OUT)
    p.add_argument("--inputs", type=Path, default=ev.OUT.parent)
    p.add_argument("--write", action="store_true")
    p.add_argument("--git", action="store_true")
    a = p.parse_args()
    results = {
        k: audit(
            ev.read(a.folder / (k + ".json")), reference(a.inputs, k, a.git), a.git
        )
        for k in PROFILES
    }
    target = a.folder / "summary.json"
    if a.write:
        with target.open("x") as w:
            json.dump(results, w, indent=2, allow_nan=False)
            w.write("\n")
    check(results == ev.read(target), "Changed coefficient results")
    print(results)
