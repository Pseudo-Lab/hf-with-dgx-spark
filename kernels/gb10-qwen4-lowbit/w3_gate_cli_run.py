"""Exercise the exact gate choice via the offline JSONL generator."""

import argparse
import io
import json
import sys
from collections import Counter
from contextlib import redirect_stdout
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

import accuracy
import evidence as ev
import generate
import study
import torch
import w3_gate_full_check as check


def run(a):
    d = ev.read(a.folder / "measure.json")
    gate = d["config"]["gate"]
    cache = a.private / "ring-mid.safetensors"
    ev.check(study.file_hash(cache) == d["source"], "Wrong cyclic cache")
    requests = [(a.fixtures / (k + ".ids")).read_text() for k in check.narrow.CASES]
    args = [
        "generate.py",
        str(a.root),
        "--cached",
        str(cache),
        "--w3-gate",
        gate,
        *check.OPTIONS,
        *requests,
    ]
    api = generate.package("gb10-qwen4-lowbit")
    w3 = import_module(api.__name__ + ".w3")
    original = w3._gated
    hits = Counter()

    def count(x, w, labels, mapped, silu, policy):
        y = original(x, w, labels, mapped, silu, policy)
        if torch.cuda.is_current_stream_capturing():
            ev.check(policy == check.trace.MODES[gate], "CLI chose wrong mode")
            hits[str(labels.size(0))] += 1
        return y

    def loader(name):
        return api if name == "gb10-qwen4-lowbit" else generate.package(name)

    stream = io.StringIO()
    with (
        patch.object(sys, "argv", args),
        patch.object(w3, "_gated", count),
        redirect_stdout(stream),
    ):
        generate.main(loader=loader)
    rows = [
        json.loads(line)
        for line in stream.getvalue().splitlines()
        if line.startswith("{")
    ]
    outputs = {}
    for key, row in zip(check.narrow.CASES, rows, strict=True):
        outputs[key] = {k: row[k] for k in check.FIELDS} | {
            "output": accuracy.digest(row["generated_ids"]),
            "tokens": len(row["generated_ids"]),
        }
    result = {
        "parent": d["verified"],
        "options": check.OPTIONS,
        "gate": gate,
        "captured": dict(hits),
        "results": outputs,
    }
    check.cli(d, result)
    with (a.folder / "cli.json").open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print("matched", gate, dict(hits))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "private", "fixtures", "folder"):
        p.add_argument(arg, type=Path)
    run(p.parse_args())
