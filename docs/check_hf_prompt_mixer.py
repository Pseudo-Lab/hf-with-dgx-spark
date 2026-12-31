"""Replay projection, lookup and merge timings for the four-channel residual mixer."""

import argparse
import ast
import hashlib
import json
import subprocess
from pathlib import Path
from statistics import median

import check_hf_focus as cli
from hf_cli_suite import ROOT, Suite, check

KERNEL = "4f63293e17089110a918ea177d4ebcfb8c3bc0cb"
BENCHMARK = "6d5e56774416509aadeaa10ed96b8eecad31417d1ae1ecd8909dfb44f5483298"
REPORT = cli.REPORT.with_name("hf-prompt-mixer.json")
FAMILY = "Qwen4PromptMixer."
INPUTS = {
    "p17475": "c7cc7b872d027aed5269be3090584be6d6dd6e77b1e9316916780e0330b61ffb",
    "p17475_last": "4a5efa5a53337be784e262f103e5d9c43b7e7bde4d0208ba35026c8962325c85",
    "p2132": "3376cc1acc49b096debd587a9c335be81eb6d2e4531a99364c804a21dd223704",
    "p2132_last": "6d71aad6d937c615f18bb0addb42b1e748912810f7a24cd93165d788fa8ca05d",
    "p514": "3a6e9c46e284430942916d1b39c37d1c8dc24fed32f58847bdd43a4df36db9f1",
    "p514_last": "3ace6e37fbe370b470242b4304210ee3714d96cfb519d74abcad723df5036cc9",
    "p8241": "e0aaa4f395ce7b4a7bfc1731c23fff005e286ddedd9ca8a89f7d33dcb54eb35e",
    "p8241_last": "d1f569c9dc359596e00681ce2045d4a2084b978b581f50cde388b05ab37235dd",
}


def metadata():
    return {**cli.metadata(), "kernel": KERNEL, "benchmark": {"lowbit": BENCHMARK}}


LENGTHS = (514, 2132, 8241, 17475)


def suites():
    params = {}
    for n in LENGTHS:
        for inject in (True, False):
            case = f"p{n}" + ("" if inject else "_last")
            dig = INPUTS[case]
            check(len(dig) == 64 and bytes.fromhex(dig).hex() == dig, "Invalid fixture")
            params[FAMILY + case] = {
                "tokens": n,
                "inject": inject,
                "channels": 4,
                "width": 2048,
                "inner": 256,
                "tile": 64 if n <= 2048 else 32,
                "input_sha256": dig,
            }
    check(len(INPUTS) == len(set(INPUTS.values())) == 8, "Missing fixture")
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
        if isinstance(o, ast.ClassDef) and o.name == "Qwen4PromptMixer"
    ]
    (node,) = [
        o for o in cls.body if isinstance(o, ast.AnnAssign) and o.target.id == "lengths"
    ]
    check(ast.literal_eval(node.value) == LENGTHS, "Wrong lengths")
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
