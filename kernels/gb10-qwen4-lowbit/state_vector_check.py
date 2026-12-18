"""Check FP32 layout selection, complete state restoration and matched timings."""

import argparse
import json
from pathlib import Path
from statistics import median

import evidence as ev
import retrieval_check
import search_check
import vocab32_check as wide32

OUT = wide32.OUT.parent / "state-vector"
SOURCES = wide32.SOURCES | {"state_vector_check.py", "state_vector_run.py"}
ORDER = ("scalar", "vector")
TRIALS = ORDER + ORDER[::-1]
COMBINED = ("scalar", "tiles", "both", "vector")
TILED = OUT.parent / "tile-vector"


def switches(tag):
    ev.check(tag in COMBINED, "Unknown kernel configuration")
    return tag in ("vector", "both"), tag in ("tiles", "both")


def validate_gather(grid, tiles):
    item = (
        ["gather_tile_vectors_live", 256, 1, 32, 5]
        if tiles
        else ["gather_tiles_live", 256, 1, 32, 3]
    )
    ev.check(grid == [item] * 40, "Changed route capture")


options = wide32.options
inputs = wide32.inputs


def modes(tag, data):
    vector = tag == "vector"
    need = [
        (i % 8) + 8 * (i % 8 == 7) + 16 * (vector and i >= 8)
        for i in range(wide32.LIMIT - 1)
    ]
    ev.check(
        tag in ORDER
        and data["commands"] == need
        and all(type(z) is int for z in data["commands"])
        and data["release"] == [[7, vector]]
        and data["restores"] == 120 * int(vector),
        "Unexpected update or restore sequence",
    )


def summary(runs, *, combined=False):
    order = COMBINED if combined else ORDER
    by = {k: [] for k in order}
    for run, tag in zip(runs, order + order[::-1], strict=True):
        ev.check(
            run["layout"] == tag and wide32.positive(run["ns"]), "Changed schedule"
        )
        by[tag].append(run)
    count = wide32.N * wide32.LIMIT
    result = {"tokens": count, "logits": count * ev.V}
    for t, items in by.items():
        times = [v["ns"] for v in items]
        first = [min(e["first_ns"] for e in v["events"]) for v in items]
        result[t] = {
            "tps": count * 2e9 / sum(times),
            "first_ms": median(first) / 1e6,
            "ns": times,
        }
    if combined:
        for a, b in (
            ("scalar", "tiles"),
            ("vector", "both"),
            ("scalar", "both"),
            ("tiles", "both"),
            ("scalar", "vector"),
        ):
            old, new = result[a], result[b]
            result[a + "/" + b] = {
                "speedup": new["tps"] / old["tps"],
                "pairs": [x / y for x, y in zip(old["ns"], new["ns"], strict=True)],
            }
        return result
    old, new = [result[k] for k in ORDER]
    result["speedup"] = new["tps"] / old["tps"]
    result["pairs"] = [x / y for x, y in zip(old["ns"], new["ns"], strict=True)]
    return result


def audit(d, source, git, *, combined=False):
    order = COMBINED if combined else ORDER
    refs, prior = source
    retrieval_check.provenance(d, refs[0], SOURCES, git, builds=search_check.BUILDS)
    ev.check(
        d["status"] == prior["verified"]
        and d["cache"] == refs[3]
        and d["settings"] == wide32.preset.ab.local.settings(wide32.wide.PROFILE)
        and d["traces"] == ev.fingerprint(refs[1]["traces"])
        and len({z["kernel"]["commit"] for z in d["build"].values()}) == 1
        and wide32.positive(d["peak"])
        and d["peak"] >= prior["prefill_bytes"]
        and d["width"] == wide32.N
        and d["limit"] == wide32.LIMIT
        and d["group"] == wide32.queue.GROUP
        and d["panels"] == wide32.queue.PANELS
        and set(d["arms"]) == set(order),
        "Invalid target or settings",
    )
    rows = prior["runs"][0]["serial"][: wide32.N]
    for tag in order:
        v = d["arms"][tag]
        vector, tiles = switches(tag)
        wide32.arm(v, wide32.settings("p8-wide"), vector=vector, tiles=tiles)
        if combined:
            validate_gather(v["gather_grid"], tiles)
        modes("vector" if vector else "scalar", v["steps"])
        wide32.proof(rows, v["proof"])
    for run in d["runs"]:
        wide32.timing(rows, run)
    result = summary(d["runs"], combined=combined)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    options(p)
    p.add_argument("folder", type=Path, nargs="?")
    p.add_argument("--combined", action="store_true")
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    if a.folder is None:
        a.folder = TILED if a.combined else OUT
    result = audit(
        ev.read(a.folder / "result.json"), inputs(a), a.git, combined=a.combined
    )
    path = a.folder / "summary.json"
    if a.write:
        path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    ev.check(ev.read(path) == result, "Stale state vector report")
    print("FP32 state layout", result)


if __name__ == "__main__":
    main()
