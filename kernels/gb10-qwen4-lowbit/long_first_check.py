"""Verify long-first QSA scheduling across a live 32-request GB10 graph."""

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
import rust_qsa_check as prior
import state_bits_check as bits
import state_vector_check as state
import vocab32_check as wide

OUT = wide.OUT.parent / "long-first"
ORDER = ("slot", "long")
CONTROL = ("adjacent", "long")
TRIALS = ORDER + ORDER[::-1]
SOURCES = prior.SOURCES | {
    "long_first_run.py",
    "long_first_check.py",
    "torch-ext/gb10_qwen4_lowbit/group_qsa.py",
}
options = base.options
inputs = base.inputs
LENGTHS = (*group.LENGTHS, 0, 1, 2)
GRID = {
    "slot": ["group_value", 4, 32, 2, 64, 6, None],
    "long": ["group_long_first", 4, 32, 2, 64, 6, 512],
}
EDGES = (
    1,
    2,
    3,
    4,
    5,
    8,
    9,
    16,
    17,
    32,
    33,
    64,
    65,
    127,
    128,
    129,
    130,
    254,
    255,
    256,
    257,
    511,
    512,
    513,
    767,
    1023,
    1024,
    1025,
    1536,
    1537,
    2047,
    2048,
)
LOWBIT = "3a3fcdfc872bd7ea661952df065f8f35e0a46a4f34724e0ccd25027e56130fd4"
ATTN = "94a3aa92771c525413abc7913b22de89a0880ec349beca1949e56e20bca3cf93"


def positions(length):
    if length in group.LENGTHS:
        return group.positions(length)
    ev.check(length in (0, 1, 2), "Unknown context length pattern")
    values = [p - 1 for p in EDGES]
    if length == 1:
        return values[::-1]
    if length == 2:
        return [values[(i * 21 + 23) % 32] for i in range(32)]
    return values


def layout(row, tag):
    group.layout(row["qsa"], True)
    ev.check(
        row["rust_grid"] == [GRID[tag]] * 10 and row["rust_panels"] == [True] * 10,
        "Wrong Rust kernels or panel layout",
    )


def micro(item, n):
    ev.check(set(item) == {"original", "control"}, "Missing scheduling control")
    for k in ("inputs", "positions", "cos", "sin", "proof"):
        ev.check(
            item["original"][k] == item["control"][k],
            "Different attention operands or outputs",
        )
    return {
        name: group.micro(item[name], n, order=order, layout=positions)
        for name, order in (("original", ORDER), ("control", CONTROL))
    }


def audit(d, source, git):
    gold = base.target(d, source, git, SOURCES, ORDER)
    ev.check(d["attention_ptx"] == ATTN, "Changed attention PTX")
    if git:
        rev = d["build"][bits.period.summarize.ATTN.name]["kernel"]["commit"]
        device = subprocess.check_output(
            ["git", "show", rev + ":" + bits.PATH], cwd=ev.HERE
        )
        ev.check(hashlib.sha256(device).hexdigest() == ATTN, "Changed attention module")
        base.ptx(rev, LOWBIT)
    for tag in ORDER:
        row = d["arms"][tag]
        wide.arm(row, wide.settings("p8-wide"), vector=True, tiles=True, mixed=True)
        norm.layout(row, True)
        state.validate_gather(row["gather_grid"], True)
        state.modes("vector", row["steps"])
        wide.proof(gold, row["proof"])
        layout(row, tag)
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
    print("Long-first QSA", result["speedup"])


if __name__ == "__main__":
    main()
