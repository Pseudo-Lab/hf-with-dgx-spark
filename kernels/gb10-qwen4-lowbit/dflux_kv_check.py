"""Check a prefix-limited draft against the full 2,056-slot implementation."""

import argparse
import json
from pathlib import Path

import dflux_check as duo
import dflux_decision as decision
import dflux_window_check as window
import evidence as ev
import retrieval_check
import search_check

SOURCE = window.SOURCE | {"dflux_kv_check.py", "dflux_kv_run.py"}
OUT = duo.OUT.parent / "dflux-kv"
LIMITS = (128, 256, 512, 1024, 2048)
TRACES = (
    [1, 2, 5, 9, 14, 20, 27, 35],
    *([k - 9, k - 1, k, k + 1, k + 3, k + 11] for k in LIMITS[:-1]),
    [2040, 2048],
    [2048],
    [125, 133, 140],
)


def boundaries(b, compact):
    expected = [[n, n, n if compact else 0] for trace in TRACES for n in trace]
    ev.check(b["records"] == expected and len(b["sha"]) == 4, "Bad replay cursor")
    for value in b["sha"]:
        ev.sha(value)
    return b["sha"]


def layout(events, prompt):
    end = prompt - 1
    histogram = {str(k): 0 for k in LIMITS}
    for n in window.lengths(events):
        end += n
        ev.check(1 <= end <= 2048, "Invalid prefix")
        k = next(w for w in LIMITS if end <= w)
        histogram[str(k)] += 1
    return histogram


def audit(d, folder, p, git):
    base, ctrl, sha, serial = duo.controls(folder, p, git)
    retrieval_check.provenance(d, base, SOURCE, git, builds=search_check.BUILDS)
    prior = ev.read(folder / "dflux-window" / (p + ".json"))
    window.audit(prior, folder, p, git)
    runs = d["runs"]
    ev.check(
        d["capacity"] == 2048
        and d["profile"] == p
        and d["cache"] == sha == d["after"]
        and d["policy"] == duo.policy("C")
        and d["settings"] == duo.previous.settings(p)
        and d["options"] == duo.previous.options(p)
        and d["control"] == ev.fingerprint(ctrl["traces"])
        and d["serial"] == serial["verified"]
        and d["baseline"] == prior["verified"]
        and d["prompts"] == prior["prompts"]
        and len({b["kernel"]["commit"] for b in d["build"].values()}) == 1
        and len(runs) == len(decision.ORDER)
        and "".join(x["arm"] for x in runs) == decision.ORDER,
        "Wrong target or measurement order",
    )
    anchor = prior["runs"][1]
    ev.check(anchor["arm"] == "B", "Expected fixed context")
    summaries = {}
    for i, u in enumerate(runs):
        a = u["arm"]
        compact = a == "B"
        ev.check(
            u["control"] == d["control"]
            and set(u["timed"]) == set(duo.CASES)
            and u["draft_bytes"] == anchor["draft_bytes"] < u["allocated"] <= u["peak"]
            and all(
                duo.positive(u[k])
                for k in (
                    "allocated",
                    "setup_ns",
                    "peak",
                    "draft_bytes",
                    "paths",
                    "graphs",
                    "windows",
                )
            )
            and u["graphs"]
            == u["paths"]
            == u["windows"]
            == (len(LIMITS) if compact else 1),
            "Changed draft or graph",
        )
        if i < 2:
            summaries[a] = {
                "ns": {name: [] for name in duo.CASES},
                "total_ns": [0, 0],
                "allocated": [],
                "peak": [],
                "setup_ns": [],
            }
            ev.check(
                set(u["cases"]) == set(duo.CASES)
                and boundaries(u["boundary"], compact) == runs[0]["boundary"]["sha"],
                "Changed boundary proposal or KV",
            )
        else:
            ev.check(not u["cases"] and "boundary" not in u, "Repeated diagnostic")
        s = summaries[a]
        for k in ("allocated", "setup_ns", "peak"):
            s[k].append(u[k])
        for name, t in u["timed"].items():
            target = serial["blocks"][name]["target"]
            item = anchor["cases"][name]["proof"]["8"]
            if i < 2:
                ev.check(
                    u["cases"][name]
                    == {k: item[k] for k in ("events", "target", "hashes")},
                    "Changed KV, proposals, confidence or target",
                )
            ev.check(
                t["events"] == ev.fingerprint(item["events"])
                and t["cache"] == ev.fingerprint(target["cache"])
                and t["output"] == target["output"]
                and all(duo.positive(t[k]) for k in ("first_ns", "last_ns", "total_ns"))
                and t["first_ns"] < t["last_ns"] <= t["total_ns"],
                "Changed schedule, output, cache or timing",
            )
            s["total_ns"][i // 2] += t["total_ns"]
            s["ns"][name].append(t["total_ns"])
    for s in summaries.values():
        s["rate"] = 4 * duo.N * 1e9 / sum(s["total_ns"])
    a, b = (summaries[k]["total_ns"] for k in "AB")
    positions = {
        name: layout(anchor["cases"][name]["proof"]["8"]["events"], prompt)
        for name, prompt in zip(duo.CASES, duo.previous.peer.INPUT_LENGTHS, strict=True)
    }
    return {
        "prefix_limit": positions,
        "arms": summaries,
        "pct": 100 * (sum(a) / sum(b) - 1),
        "halves": [100 * (x / y - 1) for x, y in zip(a, b, strict=True)],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=OUT)
    parser.add_argument("--inputs", type=Path, default=OUT.parent)
    parser.add_argument("--git", action="store_true")
    parser.add_argument("--write", action="store_true")
    a = parser.parse_args()
    result = {}
    builds = set()
    for p in duo.PROFILES:
        d = ev.read(a.folder / (p + ".json"))
        builds.add(ev.fingerprint(d["build"]))
        result[p] = audit(d, a.inputs, p, a.git)
        print(p, result[p]["pct"])
    ev.check(len(builds) == 1, "Different kernel packages")
    path_out = a.folder / "summary.json"
    body = json.dumps(result, allow_nan=False, indent=2, sort_keys=True) + "\n"
    if a.write:
        path_out.write_bytes(body.encode())
    ev.check(path_out.read_bytes() == body.encode(), "Changed summary")
