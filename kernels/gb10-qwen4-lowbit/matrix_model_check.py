"""Match 80 CPU and GPU code streams and compare 450 answers with a fixed-grid control."""

import argparse
import json
import subprocess
from pathlib import Path

import evidence as ev
import matrix_grid_check as grid
import radix_model_check as packet

OUT = ev.OUT.parent / "matrix-model"
ARM = "packet2"
EXTRA = grid.SOURCES | {"matrix_model_check.py", "matrix_model_run.py"}
SOURCES = packet.SOURCES | EXTRA
base = packet.base
ORDER = packet.ORDER
TAGS = packet.TAGS
schedule = packet.schedule
storage = packet.storage
calls = packet.calls
identities = packet.identities
conversion = packet.conversion


def matrix_tables(fit):
    ev.check(len(fit["levels"]) == len(fit["matrices"]) == 80, "Expected 80 matrices")
    tables = {}
    for i, (row, levels) in enumerate(zip(fit["matrices"], fit["levels"], strict=True)):
        key = (i // 2, packet.mix.fit.GEOMETRY[i % 2][0])
        ev.check((row["layer"], row["side"]) == key, "Unexpected matrix order")
        tables[key] = grid.pad(levels)
    return tables


def references(inputs, git):
    refs, controls, original, _, plan, grams, anchors = packet.references(inputs, git)
    fit, summary = grid.verify(inputs / "matrix-grid", inputs, git)
    ev.check(
        fit["parents"][0] == original["verified"]
        and summary["full"]["bytes"] == storage(plan, ARM, ARM)["bytes"],
        "Different codebook parent",
    )
    return (
        refs,
        controls,
        fit | {"rows": fit["matrices"]},
        matrix_tables(fit),
        plan,
        grams,
        anchors,
    )


def audit(d, inputs, arm, git):
    ev.check(arm == ARM and d["arm"] == ARM, "Expected two-bit PLE")
    return packet.audit(d, inputs, arm, git, extra_sources=EXTRA)


def implementations(a, b):
    # Compare all sources of the four kernel packages, including PTX, not
    # just modules imported by the benchmark. CLI and CPU fitting can vary.
    allowed = {
        ev.HERE.name + "/" + name
        for name in (
            "matrix_grid.py",
            "matrix_grid.rs",
            "matrix_grid_check.py",
            "test_matrix_grid.py",
            "mix23_model_run.py",
            "radix_model_check.py",
            "matrix_model_check.py",
            "matrix_model_run.py",
            "test_matrix_model.py",
        )
    }

    def revision(d):
        return d["build"][ev.HERE.name]["kernel"]["commit"]

    paths = subprocess.check_output(
        [
            "git",
            "diff",
            "--no-ext-diff",
            "--no-renames",
            "--name-only",
            "--relative",
            revision(a),
            revision(b),
            "--",
            ".",
        ],
        cwd=ev.HERE.parent,
        text=True,
    ).splitlines()
    ev.check(set(paths) <= allowed, "Kernel packages changed between controls")


def match(a, b):
    """Only compare the grid. All embeddings, operator sources and widths agree."""
    for k in (
        "arm",
        "controls",
        "anchors",
        "assignment",
        "bits",
        "capacity",
        "fit",
        "inputs",
        "panel",
        "ple_fit",
        "revision",
        "source",
        "model",
    ):
        ev.check(a[k] == b[k], "Changed control " + k)
    for model in (a, b):
        builds = model["build"].values()
        ev.check(
            len({x["kernel"]["commit"] for x in builds}) == 1, "Mixed kernel builds"
        )
    for k, h in a["sources"].items():
        if k not in ("mix23_model_run.py", "radix_model_check.py"):
            ev.check(b["sources"][k] == h, "Changed implementation " + k)

    def shards(d):
        return [(r["source"], r["packed"]) for r in d["shards"]]

    ev.check(shards(a) == shards(b), "Different n-gram weights")
    diff = 0
    for old, new in zip(a["matrices"], b["matrices"], strict=True):
        ev.check(
            all(old[k] == new[k] for k in ("input", "side", "layer")),
            "Different experts",
        )
        same = old["canonical"] == new["canonical"]
        for tag in TAGS:
            x, y = old["stores"][tag], new["stores"][tag]
            ev.check(
                x["bytes"] == y["bytes"] and (x["sha256"] == y["sha256"]) == same,
                "Unexpected change in packed payload",
            )
        diff += int(not same)
    return diff


def study(folder, inputs, git):
    original = packet.references(inputs, git)
    old = ev.read(inputs / "radix-model" / (ARM + ".json"))
    anchor = packet.audit(old, original, ARM, git)
    refs = references(inputs, git)
    new = ev.read(folder / (ARM + ".json"))
    current = audit(new, refs, ARM, git)
    ev.check(anchor["storage"] == current["storage"], "Different physical budget")
    n = match(old, new)
    if git:
        implementations(old, new)

    def results(d):
        return [r["result"] for r in d["passes"][0]["answers"]]

    contrast = base.panel.contrasts(
        {"global": {"results": results(old)}}, results(new), controls=("global",)
    )["global"]
    return {
        "original": old["verified"],
        "record": new["verified"],
        "fit": new["fit_all"],
        "changed_streams": n,
        "versus_global": contrast,
        "model": current,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", nargs="?", type=Path, default=OUT)
    p.add_argument("--inputs", type=Path, default=ev.OUT.parent)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    out = study(a.folder, a.inputs, a.git)
    path = a.folder / "summary.json"
    if a.write:
        path.write_text(
            json.dumps(out, ensure_ascii=True, allow_nan=False, indent=2) + "\n"
        )
    ev.check(ev.read(path) == out, "Changed grid report")
    print(out["changed_streams"], out["versus_global"]["delta_pp"])
