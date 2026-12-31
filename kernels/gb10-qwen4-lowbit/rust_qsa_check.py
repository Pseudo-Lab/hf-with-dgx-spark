"""Check Rust 32-way short QSA buffers, launch grids and model outputs."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import evidence as ev
import group_qsa_check as group
import mixed_panel_check as panels
import predicated_check as base
import row_norm_check as norm
import state_bits_check as bits
import state_vector_check as state
import vocab32_check as wide

OUT = wide.OUT.parent / "rust-qsa"
ORDER = ("group", "rust")
TRIALS = ORDER + ORDER[::-1]
SOURCES = group.SOURCES | {
    "rust_qsa_run.py",
    "rust_qsa_check.py",
    "state_bits_check.py",
}
options = base.options
inputs = base.inputs
LENGTHS = group.LENGTHS
GRID = [["group_value", 4, 32, 2, 64, 6]]
ATTN = "8df0cacc08019a6358acc3ae16ec7369277cd4480913ec2fd590e42de2e2d900"


def layout(row, rust):
    group.layout(row["qsa"], True)
    ev.check(
        row["rust_grid"] == (GRID * 10 if rust else [])
        and row["rust_panels"] == [rust] * 10,
        "Wrong Rust kernels or panel layout",
    )


def micro(item, n):
    return group.micro(item, n, order=ORDER)


def audit(d, source, git):
    gold = base.target(d, source, git, SOURCES, ORDER)
    ev.check(d["attention_ptx"] == ATTN, "Changed attention PTX")
    if git:
        rev = d["build"][bits.period.summarize.ATTN.name]["kernel"]["commit"]
        device = subprocess.check_output(
            ["git", "show", rev + ":" + bits.PATH], cwd=ev.HERE
        )
        ev.check(hashlib.sha256(device).hexdigest() == ATTN, "Changed attention module")
        base.ptx(rev, bits.LOWBIT)
    for tag in ORDER:
        row = d["arms"][tag]
        wide.arm(row, wide.settings("p8-wide"), vector=True, tiles=True, mixed=True)
        norm.layout(row, True)
        state.validate_gather(row["gather_grid"], True)
        state.modes("vector", row["steps"])
        wide.proof(gold, row["proof"])
        layout(row, tag == "rust")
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
    ev.check(ev.read(path) == result, "Stale Rust QSA result")
    print("Rust QSA", result)


if __name__ == "__main__":
    main()
