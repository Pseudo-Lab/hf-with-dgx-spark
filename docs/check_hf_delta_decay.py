"""Verify all five FP32 planes of the CUDA Rust inline decay benchmark."""

import argparse
import ast
import hashlib
import json
import subprocess
from pathlib import Path
from statistics import median

import check_hf_focus as cli
from hf_cli_suite import ROOT, Suite, check

KERNEL = "027fca076a1a994067ab82d696d7964d87cf5624"
BENCHMARK = "0277b1015894c7e510943b05ff472c239ad96367a0748455527a2fece9a4d030"
REPORT = cli.REPORT.with_name("hf-delta-decay.json")
FAMILY = "Qwen4DeltaDecay."
INPUTS = {
    "p17475": "328d6388f38f20c1d164525d08e04545fcba0e1638f778304ec792ceff8b45b9",
    "p2132": "7d91943766d59524467db2fde3b6d3b52b3e038e541ce4fbf9d7f99e084a5fb9",
    "p32768": "f680c50c7981dcea00c6d298d5ec652acdd36950d48b9108cedcebdbd2bf006a",
    "p514": "f2f413e08dfc94f0f9f220f210f12f8335493b296ab2254f40c975f26b8dc8ee",
    "p8241": "0c7a35210fa872f0c5f23d9e4c1186c68fa23b1180845aeb5ee9ab461f02a950",
}


def metadata():
    return {**cli.metadata(), "kernel": KERNEL, "benchmark": {"attention": BENCHMARK}}


LENGTHS = (514, 2132, 8241, 17475, 32768)


def suites():
    params = {}
    for n in LENGTHS:
        case = f"p{n}"
        dig = INPUTS[case]
        check(len(dig) == 64 and bytes.fromhex(dig).hex() == dig, "Invalid fixture")
        k = 32 * ((n + 63) // 64)
        params[FAMILY + case] = {
            "tokens": n,
            "ctas": k,
            "heads": 32,
            "chunk": 64,
            "output_words": k * 36864,
            "removed_bytes": 4 * k * 4224,
            "input_sha256": dig,
        }
    check(len(INPUTS) == len(set(INPUTS.values())) == 5, "Missing fixture")
    return {
        "attention": Suite(
            "gb10-qwen4-attention",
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
        [
            "git",
            "show",
            KERNEL + ":kernels/gb10-qwen4-attention/benchmarks/benchmark.py",
        ],
        cwd=ROOT,
    )
    (cls,) = [
        o
        for o in ast.parse(src).body
        if isinstance(o, ast.ClassDef) and o.name == "Qwen4DeltaDecay"
    ]
    (node,) = [
        o for o in cls.body if isinstance(o, ast.AnnAssign) and o.target.id == "lengths"
    ]
    check(ast.literal_eval(node.value) == LENGTHS, "Wrong lengths")
    check(hashlib.sha256(src).hexdigest() == BENCHMARK, "Wrong benchmark source")


def verify(data, git):
    if git:
        check_counts()
    return cli.audit_rows(data, git, suites(), metadata(), 5)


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
