"""Replay each W3 route layout against already checked serial FP32 and cache digests."""

import argparse
import json
from pathlib import Path
from statistics import median

import evidence as ev
import gpuwerk32_check as wide
import packed_queue_check as queue
import retrieval_check
import search_check
import spark_local_check as local

WIDTHS = (8, 32)
ORDER = ("base", "routes", "routes", "base")
BASE, TUNED = ORDER[:2]
OUT = ev.OUT.parent / "w3-routes"
SOURCES = local.SOURCES | {"w3_routes_check.py", "w3_routes_run.py"}


def options(p):
    wide.options(p)
    p.add_argument("--wide", type=Path, default=wide.OUT)
    p.add_argument("--local", type=Path, default=local.OUT)


def inputs(a):
    refs = queue.references(a, wide.PROFILE)
    short = ev.read(a.local / (wide.PROFILE + ".json"))
    long = ev.read(a.wide / "w3.json")
    local.audit(short, wide.PROFILE, local.fidelity.reference(a, wide.PROFILE), a.git)
    wide.audit(long, refs, a.git)
    ev.check(short["checkpoint"] == long["cache"] == refs[3], "Weight mismatch")
    return refs, short, long


def layout(width, name):
    ev.check(width in WIDTHS and name in (BASE, TUNED), "Invalid W3 test")
    if width == 8:
        return ["w3_up4" if name == TUNED else "w3_up", "w3_down"] * 40
    if name == TUNED:
        return [k.replace("w3_tiles_", "w3_planar_tiles_") for k in wide.launches()]
    return wide.launches()


def expected(short, long, width):
    if width == 8:
        return [short["serial"][i] for n, t, i in local.waves() if n == width]
    return [v["serial"] for v in long["runs"]]


def proof(rows, got, width):
    ev.check(
        got["results"] == rows and len(got["schedule"]) == len(rows),
        "Changed logits, cache or output",
    )
    if width == 8:
        ev.check(
            got["schedule"] == [[i, 0, r["tokens"] - 1] for i, r in enumerate(rows)],
            "Changed slot ownership",
        )
    else:
        ev.check(
            type(got["heads"]) is int
            and got["heads"] >= 4
            and got["plans"] == got["heads"] * 40,
            "Wrong grouped prefill",
        )


def timing(rows, got, run, width):
    if width == 8:
        local.times(run, rows)
    else:
        schedule = wide.timeline(run["events"], rows, run["ns"])
        ev.check(
            [list(t) for t in schedule] == got["schedule"]
            and run["steps"] == max(t[-1] for t in schedule),
            "Changed queue schedule",
        )


def summary(runs, tokens):
    ev.check([r["layout"] for r in runs] == list(ORDER), "Expected ABBA")
    durations = [sum(z["ns"] for z in r["waves"]) for r in runs]
    ev.check(all(type(n) is int and n > 0 for n in durations), "Missing trial")
    pairs = [durations[0] / durations[1], durations[3] / durations[2]]
    result = {
        "tokens_per_pass": tokens,
        "logits_per_pass": tokens * ev.V,
        "elapsed_ns": durations,
        "pairs": pairs,
    }
    for name in (BASE, TUNED):
        active = [z for r in runs if r["layout"] == name for z in r["waves"]]
        elapsed = sum(z["ns"] for z in active)
        # The first wave starts when the timer starts. Later requests can
        # wait in a FIFO, so do not mix their first-token times with C8.
        result[name] = {
            "tps": tokens * 2e9 / elapsed,
            "first_ms": median(min(e["first_ns"] for e in z["events"]) for z in active)
            / 1e6,
        }
    result["speedup"] = result[TUNED]["tps"] / result[BASE]["tps"]
    return result


def verify(d, data, git):
    refs, short, long = data
    retrieval_check.provenance(d, refs[0], SOURCES, git, builds=search_check.BUILDS)
    ev.check(
        d["sources_verified"] == [short["verified"], long["verified"]]
        and d["checkpoint"] == refs[3]
        and d["settings"] == local.settings(wide.PROFILE)
        and d["traces"] == ev.fingerprint(refs[1]["traces"])
        and len({m["kernel"]["commit"] for m in d["build"].values()}) == 1
        and type(d["peak"]) is int
        and d["peak"] > 0,
        "Wrong weights, serial checks or decoder settings",
    )
    result = {}
    for group, width in zip(d["groups"], WIDTHS, strict=True):
        rows = expected(short, long, width)
        ev.check(
            group["width"] == width
            and group["group"] == queue.GROUP
            and group["options"]
            == ({} if width == 8 else {"skip_idle": True, **queue.PANELS})
            and group["limit"] == (local.LIMIT if width == 8 else wide.LIMIT)
            and set(group["arms"]) == {BASE, TUNED},
            "Wrong worker",
        )
        for name, arm in group["arms"].items():
            ev.check(
                arm["calls"] == layout(width, name)
                and type(arm["setup_ns"]) is int
                and arm["setup_ns"] > 0,
                "Missing captured operator or setup time",
            )
            for row, got in zip(rows, arm["proofs"], strict=True):
                proof(row, got, width)
        for trial, name in zip(group["runs"], ORDER, strict=True):
            ev.check(trial["layout"] == name, "Timing order")
            for row, got, run in zip(
                rows, group["arms"][name]["proofs"], trial["waves"], strict=True
            ):
                timing(row, got, run, width)
        result[str(width)] = summary(
            group["runs"], sum(r["tokens"] for wave in rows for r in wave)
        )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    options(p)
    p.add_argument("folder", type=Path, nargs="?", default=OUT)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    data = inputs(a)
    result = verify(ev.read(a.folder / "comparison.json"), data, a.git)
    file = a.folder / "summary.json"
    text = json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if a.write:
        file.write_text(text)
    ev.check(file.read_text() == text, "Stale W3 report")
    print("Verified W3 replay", result)


if __name__ == "__main__":
    main()
