"""Check the 32-query QSA capture, slot isolation and end-to-end throughput."""

import argparse
import json
from pathlib import Path

import evidence as ev
import mixed_panel_check as panels
import predicated_check as base
import row_norm_check as norm
import state_vector_check as state
import vocab32_check as wide

OUT = wide.OUT.parent / "group-qsa"
ORDER = ("parts", "group")
TRIALS = ORDER + ORDER[::-1]
SOURCES = norm.SOURCES | {"group_qsa_run.py", "group_qsa_check.py"}
options = base.options
inputs = base.inputs
LENGTHS = (128, 384, 640, 1600)
LAYERS = tuple(range(3, 40, 4))
FIELDS = ("output", "keys", "values", "groups", "tail")


def layout(d, group):
    n = 32 if group else 8
    kv = 16 if group else 8
    ev.check(
        d["append"] == [[i, n] for i in LAYERS for _ in range(32 // n)]
        and d["kv"] == [[i, kv] for i in LAYERS for _ in range(32 // kv)]
        and d["requests"] == 32
        and d["capacity"] == 2048,
        "QSA layer order, panel width or KV projection changed",
    )


def positions(length):
    ev.check(length in LENGTHS, "Unknown length")
    return [length - 64 + (j * 71) % 128 for j in range(32)]


def micro(item, length, *, order=ORDER, layout=positions):
    ev.check(
        item["positions"] == layout(length)
        and len(item["proof"]) == len(LAYERS)
        and len(item["trials"]) == 16,
        "Partial attention run",
    )
    for tensors in item["proof"]:
        ev.check(set(tensors) == set(FIELDS), "Incomplete state")
        for a, b in tensors.values():
            ev.sha(a)
            ev.check(a == b, "Attention output or cache changed")
    for key in ("inputs", "cos", "sin"):
        ev.sha(item[key])
    times = {tag: [] for tag in order}
    for i, pair in enumerate(item["trials"]):
        for want, (tag, ns) in zip(
            order[:: 1 if i % 2 == 0 else -1], pair, strict=True
        ):
            ev.check(
                tag == want and type(ns) is int and ns > 0, "Changed timing or order"
            )
            times[tag].append(ns)
    a, b = times.values()
    ratios = [sum(a[i : i + 2]) / sum(b[i : i + 2]) for i in range(0, 16, 2)]
    return {
        "layer_us": [sum(t) / (16000 * len(LAYERS)) for t in times.values()],
        "speedup": sum(a) / sum(b),
        "pairs": ratios,
        "wins": sum(v > 1 for v in ratios),
    }


def audit(d, source, git):
    gold = base.target(d, source, git, SOURCES, ORDER)
    for tag in ORDER:
        row = d["arms"][tag]
        wide.arm(row, wide.settings("p8-wide"), vector=True, tiles=True, mixed=True)
        norm.layout(row, True)
        state.validate_gather(row["gather_grid"], True)
        state.modes("vector", row["steps"])
        wide.proof(gold, row["proof"])
        layout(row["qsa"], tag == "group")
    for trial in d["runs"]:
        wide.timing(gold, trial)
    result = panels.summary(d["runs"], order=ORDER)
    result["micro"] = {
        str(n): micro(item, n) for n, item in zip(LENGTHS, d["micro"], strict=True)
    }
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    options(p)
    p.add_argument("folder", type=Path, nargs="?", default=OUT)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    result = audit(ev.read(a.folder / "result.json"), inputs(a), a.git)
    path = a.folder / "summary.json"
    if a.write:
        path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    ev.check(ev.read(path) == result, "Stale grouped QSA result")
    print("Grouped QSA", result)


if __name__ == "__main__":
    main()
