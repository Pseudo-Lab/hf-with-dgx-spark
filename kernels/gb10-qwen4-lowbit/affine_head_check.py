"""Audit the Channel4 head, every retained-row count and the full decoding schedules."""

import argparse
import json
import statistics
from pathlib import Path

import budgets
import dflux_check as duo
import evidence as ev
import retrieval_check
import search_check

OUT = duo.OUT.parent / "affine-head"
SOURCES = duo.SOURCES | {"affine_head_check.py", "affine_head_run.py", "budgets.py"}
ORDER = ("AF", "CF", "CS", "AS", "AS", "CS", "CF", "AF")
MICRO = "FSSFSFFS"
BYTES = ev.V * (1024 + 16 * 4 + 4) + 2048 * 4
PROFILE = "channel4"


NATIVE_BYTES = ev.V * 2 * 4


def settings(head, *, native=False):
    ev.check(head in ("F", "S"), "Unknown target head")
    return {
        **duo.previous.settings(PROFILE),
        **({"native_head": True} if head == "S" and native else {}),
        "screen_head": head == "S",
        "screen_bits": 4 if head == "S" else 5,
    }


def sources(folder, git):
    roots = duo.controls(folder, PROFILE, git)
    base = ev.read(folder / "dflux/channel4.json")
    duo.verify(base, folder, PROFILE, git)
    return *roots, base


def widths(events, arm, n=duo.N):
    tail = duo.schedule(events, arm, n)["tail"]
    return [k + 1 for k, _ in events] + [1] * tail


def micro(data, expected):
    ev.sha(data["sha"])
    rows = data["rows"]
    times = data["ns"]
    ev.check(
        [k for k, _ in rows] == expected
        and all(
            duo.positive(k) and type(c) is int and k <= c <= k * ev.V for k, c in rows
        )
        and len(times) == len(MICRO)
        and all(duo.positive(t) for t in times),
        "Wrong replay sizes or time",
    )
    samples = {
        k: statistics.median(t for t, h in zip(times, MICRO, strict=True) if h == k)
        / len(rows)
        / 1000
        for k in "FS"
    }
    return {
        "us": samples,
        "speedup": samples["F"] / samples["S"],
        "invocations": len(rows),
        "kept": sum(c for _, c in rows),
        "rows": sum(expected) * ev.V,
        "max_per_position": max(c / k for k, c in rows),
    }


def compare(runs):
    output = {}
    for arm in ("A", "C"):
        cases = {}
        for name in (*duo.CASES, "both"):
            times = {}
            for h in "FS":
                series = [
                    sum(
                        t["total_ns"]
                        for k, t in x["timed"].items()
                        if name in ("both", k)
                    )
                    for x in runs
                    if x["key"] == arm + h
                ]
                times[h] = series
            a, b = (times[k] for k in "FS")
            tokens = (4 if name == "both" else 2) * duo.N
            cases[name] = {
                "ns": times,
                "end_to_end": {k: tokens * 1e9 / sum(v) for k, v in times.items()},
                "pct": 100 * (sum(a) / sum(b) - 1),
                "halves": [100 * (x / y - 1) for x, y in zip(a, b, strict=True)],
            }
        output[arm] = cases
    return output


def verify(d, folder, git, *, native=False):
    extra = NATIVE_BYTES if native else BYTES
    ref, ctrl, sha, serial, base = sources(folder, git)
    retrieval_check.provenance(d, ref, SOURCES, git, builds=search_check.BUILDS)
    original = ev.read(folder / "channel4/channel4/target.json")
    ev.check(
        d["profile"] == PROFILE
        and d["capacity"] == 2048
        and d["cache"] == sha == original["cache"] == d["after"]
        and d["model_bytes"] == original["model_bytes"] == 27743878392
        and original["tables"] == 512
        and d["serial"] == serial["verified"]
        and d["baseline"] == base["verified"]
        and len({b["kernel"]["commit"] for b in d["build"].values()}) == 1
        and d["prompts"] == dict(zip(duo.CASES, duo.previous.IDS, strict=True)),
        "Wrong checkpoint, draft or inputs",
    )
    runs = d["runs"]
    ev.check(tuple(x["key"] for x in runs) == ORDER, "Bad order")
    probes = {}
    costs = {}
    free = {}
    for i, x in enumerate(runs):
        arm, h = x["key"]
        original_arm = next(v for v in base["runs"] if v["arm"] == arm)
        expected_graphs = (8 if arm == "A" else 6) if h == "S" else 0
        ev.check(
            x["policy"] == duo.policy(arm)
            and x["settings"] == settings(h, native=native)
            and x.get("native", 0) == (expected_graphs if native else 0)
            and x["draft_bytes"] == original_arm["draft_bytes"]
            and x["index_bytes"] == (extra if h == "S" else 0)
            and x["seeds"] == x["reranks"] == expected_graphs
            and x["paths"] == (0 if arm == "A" else 8)
            and x["initial"] is (i < 4)
            and all(
                duo.positive(x[k])
                for k in ("draft_bytes", "allocated", "setup_ns", "peak")
            )
            and d["model_bytes"] + x["draft_bytes"] + x["index_bytes"]
            <= x["allocated"]
            <= x["peak"]
            and set(x["timed"]) == set(duo.CASES),
            "Different graph, head, inputs or memory",
        )
        if i < 4:
            ev.check(
                x["traces"] == ev.fingerprint(ctrl["traces"])
                and set(x["checks"]) == set(duo.CASES),
                "Different short controls",
            )
        else:
            ev.check(
                "traces" not in x and "checks" not in x,
                "Unexpected repeat verification",
            )
        costs.setdefault(x["key"], []).append(
            [x[k] for k in ("setup_ns", "allocated", "peak")]
        )
        for name, t in x["timed"].items():
            target = serial["blocks"][name]["target"]
            proof = original_arm["proof"][name]
            rows = widths(proof["events"], arm)
            ev.check(
                t["events"] == ev.fingerprint(proof["events"])
                and t["output"] == target["output"]
                and t["cache"] == ev.fingerprint(target["cache"])
                and type(t["projected"]) is int
                and t["projected"] == (sum(rows) if h == "S" else 0)
                and all(duo.positive(t[k]) for k in ("first_ns", "last_ns", "total_ns"))
                and t["first_ns"] < t["last_ns"] <= t["total_ns"],
                "Timed decisions differ from serial output",
            )
            if i >= 4:
                continue
            sample = x["checks"][name]
            eos = sample["free"]
            ev.check(
                sample["proof"] == proof
                and free.setdefault((arm, name), eos) == eos
                and target["first_unmasked_eos"] is None
                and eos["tokens"] == duo.N
                and eos["output"] == target["output"]
                and eos["cache"] == ev.fingerprint(target["cache"])
                and eos["logits"] == target["logits"]
                and eos["events"] == proof["events"]
                and type(eos["last"]) is int
                and 0 <= eos["last"] < ev.V
                and ("micro" in sample) == (h == "S"),
                "Different full logits, EOS, proposal or cache",
            )
            if h == "S":
                probes.setdefault(arm, {})[name] = micro(sample["micro"], rows)
    payload = d["model_bytes"] + original["tables"]
    return {
        "timings": compare(runs),
        "kernel": probes,
        "costs_ns_bytes": costs,
        "footprint": {
            "model": payload,
            "extra_bytes": extra,
            "model_bpw": payload * 8 / budgets.PARAMETERS,
            "with_index_bpw": (payload + extra) * 8 / budgets.PARAMETERS,
            "over_four": payload + extra - budgets.PARAMETERS // 2,
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?")
    parser.add_argument("--native", action="store_true")
    parser.add_argument("--inputs", type=Path, default=OUT.parent)
    parser.add_argument("--git", action="store_true")
    parser.add_argument("--write", action="store_true")
    a = parser.parse_args()
    if a.folder is None:
        a.folder = OUT.parent / "native-head" if a.native else OUT
    result = verify(ev.read(a.folder / "result.json"), a.inputs, a.git, native=a.native)
    dst = a.folder / "summary.json"
    body = json.dumps(result, indent=2, allow_nan=False, sort_keys=True) + "\n"
    if a.write:
        dst.write_bytes(body.encode())
    ev.check(dst.read_bytes() == body.encode(), "Changed head summary")
    print(result["timings"])
