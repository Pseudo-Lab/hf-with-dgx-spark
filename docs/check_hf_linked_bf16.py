"""Check lossless 128-position projection pairs before comparing the launch schedules."""

import argparse
import ast
import hashlib
import json
import subprocess
from pathlib import Path
from statistics import median

import check_hf_focus as cli
from hf_cli_suite import ROOT, Suite, check

KERNEL = "63a886b709f0c92f43a3da3057255bfbb6375172"
BENCHMARK = "0889c1cf3095ff46a50cc71d15d4a2af272a854faa12f9eb340fd484a8ae3fd1"
REPORT = cli.REPORT.with_name("hf-linked-bf16.json")
FAMILY = "Qwen4LinkedBF16."
INPUTS = {
    "joint_linked": "60f908fe1803c403ead3bc48adf466335967e742db9a7cee025625fff602930d",
    "joint_split": "60f908fe1803c403ead3bc48adf466335967e742db9a7cee025625fff602930d",
    "out_linked": "a2b6f6cd3d41f7ac3b219735c10838c75fcc925dec0a25833bdcdd65a99fea9c",
    "out_split": "a2b6f6cd3d41f7ac3b219735c10838c75fcc925dec0a25833bdcdd65a99fea9c",
    "query_linked": "5473268f1ff9ce20008f46b458578a38bd1c792f457429c52186a19e0bb25574",
    "query_split": "5473268f1ff9ce20008f46b458578a38bd1c792f457429c52186a19e0bb25574",
    "vocab_linked": "fbe4570a19e96ca76f78074e30021d9611d6ab17b6eeb2dc2d0d9ac78816d2dd",
    "vocab_split": "fbe4570a19e96ca76f78074e30021d9611d6ab17b6eeb2dc2d0d9ac78816d2dd",
}


def metadata():
    return {**cli.metadata(), "kernel": KERNEL, "benchmark": {"lowbit": BENCHMARK}}


SHAPES = (
    ("joint", 2048, 12288, 32),
    ("query", 2048, 8192, 32),
    ("out", 4096, 2048, 16),
    ("vocab", 2048, 248320, 32),
)


def suites():
    params = {}
    for part, k, n, prev in SHAPES:
        dig = INPUTS[part + "_split"]
        check(len(dig) == 64 and bytes.fromhex(dig).hex() == dig, "Invalid fixture")
        for mode in ("split", "linked"):
            case = part + "_" + mode
            check(INPUTS[case] == dig, "Different projection inputs")
            params[FAMILY + case] = {
                "part": part,
                "input_width": k,
                "output_width": n,
                "positions": 128,
                "panels": 1 if mode == "linked" else 128 // prev,
                "output_elements": 128 * n,
                "input_sha256": dig,
            }
    check(len(INPUTS) == 8 and len(set(INPUTS.values())) == 4, "Missing fixture")
    return {
        "lowbit": Suite(
            "gb10-qwen4-lowbit",
            "",
            "",
            REPORT,
            KERNEL,
            BENCHMARK,
            {},
            dict.fromkeys(params, "cuda_graph"),
            params,
        )
    }


def check_counts():
    src = subprocess.check_output(
        ["git", "show", KERNEL + ":kernels/gb10-qwen4-lowbit/benchmarks/benchmark.py"],
        cwd=ROOT,
    )
    (cls,) = [
        o
        for o in ast.parse(src).body
        if isinstance(o, ast.ClassDef) and o.name == "Qwen4LinkedBF16"
    ]
    (node,) = [
        o for o in cls.body if isinstance(o, ast.AnnAssign) and o.target.id == "shapes"
    ]
    check(ast.literal_eval(node.value) == SHAPES, "Wrong shapes")
    check(hashlib.sha256(src).hexdigest() == BENCHMARK, "Wrong benchmark source")


def verify(data, git):
    if git:
        check_counts()
    return cli.audit_rows(data, git, suites(), metadata(), 8)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--capture", type=Path)
    p.add_argument("--output", type=Path, default=REPORT)
    p.add_argument("--git", action="store_true")
    a = p.parse_args()
    if a.capture:
        data = cli.gather(a.capture, suites(), metadata())
        verify(data, a.git)
        a.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    times = verify(json.loads(a.output.read_text()), a.git)
    for name, values in sorted(times.items()):
        print(name, round(median(values), 3), [round(v, 3) for v in values])


if __name__ == "__main__":
    main()
