"""Check lossless 32-, 64- and 128-position shared expert pairs before comparing the launch schedules."""

import argparse
import ast
import hashlib
import json
import subprocess
from pathlib import Path
from statistics import median

import check_hf_focus as cli
from hf_cli_suite import ROOT, Suite, check

KERNEL = "a529a3e4c74bd3ca04bf5d1f1ff1b0d527c6b084"
BENCHMARK = "d87de3974b0a8560a972ee4902615c288672c1ac111a6e89fb6bc64e752d37e4"
REPORT = cli.REPORT.with_name("hf-shared-expert.json")
FAMILY = "Qwen4SharedExpert."
INPUTS = {
    "down128_linked": "2aa97ac9bceb1efcb0f6d2817e24a81216858e5c2d9e25adc99855327247e938",
    "down128_split": "2aa97ac9bceb1efcb0f6d2817e24a81216858e5c2d9e25adc99855327247e938",
    "down32_linked": "c8dbff7450db58a5015e98957eebde85b4183a128a63adaf85b7a2c40a843bc1",
    "down32_split": "c8dbff7450db58a5015e98957eebde85b4183a128a63adaf85b7a2c40a843bc1",
    "down64_linked": "82156aada5dda6ddfba348a6f3722b19fd53bd650ba0e7f76815b7335e4413c5",
    "down64_split": "82156aada5dda6ddfba348a6f3722b19fd53bd650ba0e7f76815b7335e4413c5",
    "gate128_linked": "aa42dab46ef599df5ce7aca4dc8263eee2b58a5ca89c0e193b9bb4f9b5482cad",
    "gate128_split": "aa42dab46ef599df5ce7aca4dc8263eee2b58a5ca89c0e193b9bb4f9b5482cad",
    "gate32_linked": "9b3284bef10aea8cef849accff182d237cd92098f246049a76971f36272f6a1e",
    "gate32_split": "9b3284bef10aea8cef849accff182d237cd92098f246049a76971f36272f6a1e",
    "gate64_linked": "d80eeaf7bf6f7659daf3888f36be12a63309bb3e9644ce641d6a5c4c67c34afa",
    "gate64_split": "d80eeaf7bf6f7659daf3888f36be12a63309bb3e9644ce641d6a5c4c67c34afa",
}


def metadata():
    return {**cli.metadata(), "kernel": KERNEL, "benchmark": {"lowbit": BENCHMARK}}


SHAPES = (
    ("gate32", 2048, 768, 32),
    ("gate64", 2048, 768, 64),
    ("gate128", 2048, 768, 128),
    ("down32", 512, 2048, 32),
    ("down64", 512, 2048, 64),
    ("down128", 512, 2048, 128),
)


def suites():
    params = {}
    for part, k, n, pos in SHAPES:
        dig = INPUTS[part + "_split"]
        check(len(dig) == 64 and bytes.fromhex(dig).hex() == dig, "Invalid fixture")
        for mode in ("split", "linked"):
            case = part + "_" + mode
            check(INPUTS[case] == dig, "Different projection inputs")
            params[FAMILY + case] = {
                "part": part,
                "input_width": k,
                "output_width": n,
                "positions": pos,
                "panels": 1 if mode == "linked" else pos // 16,
                "output_elements": pos * n,
                "input_sha256": dig,
            }
    check(len(INPUTS) == 12 and len(set(INPUTS.values())) == 6, "Missing fixture")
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
        if isinstance(o, ast.ClassDef) and o.name == "Qwen4SharedExpert"
    ]
    (node,) = [
        o for o in cls.body if isinstance(o, ast.AnnAssign) and o.target.id == "shapes"
    ]
    check(ast.literal_eval(node.value) == SHAPES, "Wrong shapes")
    check(hashlib.sha256(src).hexdigest() == BENCHMARK, "Wrong benchmark source")


def verify(data, git):
    if git:
        check_counts()
    return cli.audit_rows(data, git, suites(), metadata(), 12)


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
