"""Offline audit of the shared expert and the BF16 subnormal projection cases."""

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path

import evidence as ev
import gate_round_check as oracle
import mixed_panel_check as panels
import predicated_check as base
import state_vector_check as state
import vocab32_check as wide

OUT = wide.OUT.parent / "shared-down"
ORDER = ("triton", "rust")
TRIALS = ORDER + ORDER[::-1]
WIDTHS = (1, 2, 4, 8, 16)
SHAPES = {
    "shared": (2048,),
    "keys": (8192, 2048),
    "delta": (32, 32),
    "index": (512, 512, 640),
    "rust_delta": (32, 32),
}
FILES = ("delta.py", "lexical.py", "moe.py", "small.py")
SOURCES = oracle.SOURCES | {
    "shared_down_check.py",
    "shared_down_run.py",
    "shared_down_edge.py",
    "mixed_panel_check.py",
}
PREVIOUS = "4a87c2a22d78f5e1efd71bfda554a4380d731b8e"
AFTER = "e1ae2c33a41a7ee8086fc89f8db8d7e17b54cde3bfa44da89b044cd9e061ee2d"
options = base.options
inputs = base.inputs


def totals(key):
    dims = SHAPES[key]
    return {
        str(n): sum(oracle.edge_errors(m)[oracle.WIDTHS.index(n)] for m in dims)
        for n in WIDTHS
    }


def devices(actual):
    expected = {
        k: {"sha256": oracle.ASSEMBLERS.get(k), "mismatches": [0] * 16}
        for k in oracle.VERSIONS
    }
    ev.check(actual == expected, "Unexpected compiler or projection mismatch")


def legacy(d, rev, git):
    ev.check(set(d) == {"legacy", "current"}, "Missing before or after")
    changes = {}
    for tag, commit in (("legacy", PREVIOUS), ("current", rev)):
        row = d[tag]
        ev.check(
            row["commit"] == commit and set(row["sources"]) == set(FILES),
            "Different source revision",
        )
        for name, digest in row["sources"].items():
            ev.check(re.fullmatch("[0-9a-f]{64}", digest), "Missing source digest")
            if git:
                path = Path(base.PATH).with_name(name)
                data = subprocess.check_output(
                    ["git", "show", f"{commit}:{path}"], cwd=ev.HERE
                )
                ev.check(
                    hashlib.sha256(data).hexdigest() == digest,
                    "Different projection module",
                )
        actual = row["counts"]
        ev.check(set(actual) == set(SHAPES), "Unexpected projection families")
        changes[tag] = {}
        for k, sizes in SHAPES.items():
            expected = (
                totals(k)
                if tag == "legacy" and k != "rust_delta"
                else dict.fromkeys(map(str, WIDTHS), 0)
            )
            ev.check(actual[k] == expected, "Unexpected BF16 errors in " + k)
            changes[tag][k] = {
                "elements": sum(sizes) * sum(WIDTHS),
                "different": sum(expected.values()),
            }
    return changes


def layout(grid):
    ev.check(grid == [[16, 512, 2048, 512]] * 80, "Unexpected shared projection calls")


def micro(d):
    expected = d["expected"]
    ev.check(
        re.fullmatch("[0-9a-f]{64}", expected)
        and d["outputs"] == dict.fromkeys(ORDER, expected),
        "Projection results changed",
    )
    times = {tag: [] for tag in ORDER}
    ev.check(len(d["trials"]) == 16, "Expected eight timing pairs")
    for j, t in enumerate(d["trials"]):
        for tag, (name, ns) in zip(ORDER[:: 1 if j % 2 == 0 else -1], t, strict=True):
            ev.check(tag == name and wide.positive(ns), "Wrong timing order or length")
            times[tag].append(ns)
    a, b = times.values()
    pairs = [sum(a[i : i + 2]) / sum(b[i : i + 2]) for i in range(0, 16, 2)]
    return {
        "us": [sum(q) / 16000 for q in (a, b)],
        "pairs": pairs,
        "wins": sum(x > 1 for x in pairs),
        "speedup": sum(a) / sum(b),
    }


def audit(d, source, git):
    gold = base.target(d, source, git, SOURCES, ORDER)
    rev = d["build"][ev.HERE.name]["kernel"]["commit"]
    if git:
        base.ptx(rev, AFTER)
    for tag in ORDER:
        row = d["arms"][tag]
        wide.arm(row, wide.settings("p8-wide"), vector=True, tiles=True, mixed=True)
        layout(row["shared_grid"])
        state.validate_gather(row["gather_grid"], True)
        state.modes("vector", row["steps"])
        wide.proof(gold, row["proof"])
    for trial in d["runs"]:
        wide.timing(gold, trial)
    devices(d["compilers"])
    result = panels.summary(d["runs"], order=ORDER)
    result["edge"] = legacy(d["edge"], rev, git)
    result["projection"] = micro(d["projection"])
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
    ev.check(ev.read(path) == result, "Stale shared expert results")
    print("GB10 shared expert", result)


if __name__ == "__main__":
    main()
