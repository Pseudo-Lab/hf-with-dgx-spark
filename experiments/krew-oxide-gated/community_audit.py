"""Audit the local kernels-community-rs integration without GPU dependencies."""

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path

import community_probe as study

require = study.require
ROWS = (1, 31, 32, 33, 64, 96, 128, 224, 256, 512, 1024, 1568, 8192, 27104)
REVISION = "1ea95a6d251bb4ab99884e80b58fa3e4ffb83cf8"


def measured_sources():
    files = {}
    for name in study.SOURCES:
        path = (study.HERE / name).resolve().relative_to(study.ROOT)
        content = subprocess.check_output(
            ["git", "show", f"{REVISION}:{path}"], cwd=study.ROOT
        )
        files[name] = hashlib.sha256(content).hexdigest()
    return files


def check_metadata(row, gated, expected_sources):
    require(
        row["verified"]
        == study.layer.stamp({k: v for k, v in row.items() if k != "verified"}),
        "Edited record",
    )
    require(
        row["sources"] == expected_sources
        and row["upstream"] == study.community.UPSTREAM
        and row["gated"] is gated,
        "Different implementation",
    )
    manifest = row["files"]
    libs = [k for k in manifest if re.fullmatch(r"_rmsnorm_cuda_[0-9a-f]{7}\.so", k)]
    require(
        len(libs) == 1
        and set(manifest)
        == study.FILES
        | {"metadata.json", libs[0]}
        | ({"gated_gb10.py"} if gated else set()),
        "Wrong snapshot contents",
    )
    require(
        all(re.fullmatch("[0-9a-f]{64}", stamp) for stamp in manifest.values())
        and row["revision"] == manifest["metadata.json"][:40]
        and row["library"] == manifest[libs[0]],
        "Wrong variant hashes",
    )
    if gated:
        require(
            manifest["gated_gb10.py"]
            == expected_sources["tvm-ffi-ext/krew_oxide_gated/__init__.py"],
            "Wrong added gate",
        )


def counts(operator):
    total = changed = 0
    for n, item in zip(ROWS, operator["samples"], strict=True):
        v = item["mismatches"]
        require(
            item["rows"] == n and type(v) is int and 0 <= v <= n * 128,
            "Bad operator case",
        )
        for key in ("input", "ordinary", "expected"):
            require(re.fullmatch("[0-9a-f]{64}", item[key]), "Bad sample stamp")
        require(
            (item["ordinary"] == item["expected"]) == (v == 0),
            "Inconsistent mismatch count",
        )
        total += 128 * n
        changed += v
    return total, changed


def compare(old, new, model, source, original):
    for row, gated in ((old, False), (new, True), (model, True)):
        check_metadata(row, gated, source)
    require(
        new["files"] == model["files"] and old["library"] != new["library"],
        "Stale build or wrong library",
    )
    for name in ("functional.py", "torch_ops.py"):
        require(
            old["files"][name] == new["files"][name],
            "Changed original Python operation",
        )
    op = new["operator"]
    require(
        old["operator"]["samples"] == op["samples"],
        "Changed ordinary RMSNorm output or test inputs",
    )
    require(
        (op["directed"], op["guards"], tuple(op["graphs"])) == (655360, 23, ROWS),
        "Incomplete gate coverage",
    )
    total, bad = counts(op)
    m = model["model"]
    require(
        m["model"] == "Qwen/Qwen4-35B-A3B"
        and m["model_revision"] == "c93e56b88723044caa5fb44d752795e41f7a0cc8"
        and m["torch"] == "2.14.1+cu130"
        and m["kernels"] == "0.19.1"
        and m["gpu"] == "NVIDIA GB10",
        "Wrong test model or runtime",
    )
    require(
        m["original"] == original
        and m["mapped"]
        == {key: {"trace": original, "calls": 960} for key in ("version", "revision")},
        "Changed layer, scores, token IDs, dispatch or cache",
    )
    return {
        "ordinary_versus_target": bad,
        "elements": total,
        "logits_per_mapping": original["logits_count"],
        "gate_elements_per_mapping": original["hidden_count"],
    }


def audit(folder, git):
    control = json.loads(study.CONTROL.read_text())
    require(
        control["verified"]
        == study.layer.stamp({k: v for k, v in control.items() if k != "verified"}),
        "Invalid original record",
    )
    reference = control["runs"]["original"]["trace"]
    sources = (
        measured_sources()
        if git
        else {name: study.digest(study.HERE / name) for name in study.SOURCES}
    )
    return compare(
        *(
            json.loads((folder / (name + ".json")).read_text())
            for name in ("old", "new", "model")
        ),
        sources,
        reference,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=study.DEFAULT)
    p.add_argument("--git", action="store_true")
    args = p.parse_args()
    print(json.dumps(audit(args.folder, args.git), indent=2))
