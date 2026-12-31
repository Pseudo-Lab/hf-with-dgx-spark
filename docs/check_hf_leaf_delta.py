"""Audit both exact leaf schedules on the same filtered Q/K/V rows and FP32 state."""

import argparse
import ast
import hashlib
import json
import subprocess
from pathlib import Path
from statistics import median

import check_hf_focus as cli
from hf_cli_suite import ROOT, Suite, check

KERNEL = "c0ea529f9d3508fe4c66a3e8d6e46ad1670a8493"
BENCHMARK = "0268f92f3799fa6ccc22741aeb1266b5a05f74380bae6dbae88a94f5fda02ba7"
REPORT = cli.REPORT.with_name("hf-leaf-delta.json")
FAMILY = "Qwen4LeafDelta."
INPUTS = {
    "fork12": "ac76e594cc80456f9ae9c9b2c50715c929679354135e59752d29888346233826",
    "fork17": "30ec207f4ecbd4a260ca943490f9431d4cad831d7de58c2d1d971bf60626259f",
    "fork22": "9578df7fffcea7420b5821719fa121e3674ddef0c5451086b847ee8a0992e758",
    "fork32": "01e529abc42b79586eeb7dac695894d1cd9ff282d12685d00f0528e09bc3cb4e",
    "fork42": "5a692ef34ce630571a647c7fb0a07df64aff9ed52dc91277d25aa8cd04d3636a",
    "fork44": "587f739f57ea21ecde0c5bc7855701a76a8913dd9f83281eff9dde722b2af46a",
    "fork52": "5fadbc40f5d08ab278e72f1794b6d79f5ad70705147f6790d05bd66e7bd6e034",
    "fork62": "cc1678be667117ad84646b70977a2b350830dc1d5656f644cab2352654d71a4e",
    "split12": "ac76e594cc80456f9ae9c9b2c50715c929679354135e59752d29888346233826",
    "split17": "30ec207f4ecbd4a260ca943490f9431d4cad831d7de58c2d1d971bf60626259f",
    "split22": "9578df7fffcea7420b5821719fa121e3674ddef0c5451086b847ee8a0992e758",
    "split32": "01e529abc42b79586eeb7dac695894d1cd9ff282d12685d00f0528e09bc3cb4e",
    "split42": "5a692ef34ce630571a647c7fb0a07df64aff9ed52dc91277d25aa8cd04d3636a",
    "split44": "587f739f57ea21ecde0c5bc7855701a76a8913dd9f83281eff9dde722b2af46a",
    "split52": "5fadbc40f5d08ab278e72f1794b6d79f5ad70705147f6790d05bd66e7bd6e034",
    "split62": "cc1678be667117ad84646b70977a2b350830dc1d5656f644cab2352654d71a4e",
}


def metadata():
    return {**cli.metadata(), "kernel": KERNEL, "benchmark": {"attention": BENCHMARK}}


SHAPES = (12, 22, 32, 42, 52, 62, 17, 44)


def suites():
    params = {}
    for case in SHAPES:
        s, n = divmod(case, 10)
        dig = INPUTS["split" + str(case)]
        check(len(dig) == 64 and bytes.fromhex(dig).hex() == dig, "Invalid fixture")
        for mode in ("split", "fork"):
            name = mode + str(case)
            fork = mode == "fork"
            check(INPUTS[name] == dig, "Different verifier inputs")
            params[FAMILY + name] = {
                "stem": s,
                "children": n,
                "output_words": (s + n) * 4096,
                "transition_words": (s + n) * 32 * 257,
                "launches": 1 if fork else n,
                "steps": s + n if fork else (s + 1) * n,
                "input_sha256": dig,
            }
    check(len(INPUTS) == 16 and len(set(INPUTS.values())) == 8, "Missing fixture")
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
        if isinstance(o, ast.ClassDef) and o.name == "Qwen4LeafDelta"
    ]
    (node,) = [
        o for o in cls.body if isinstance(o, ast.AnnAssign) and o.target.id == "shapes"
    ]
    check(ast.literal_eval(node.value) == SHAPES, "Wrong shapes")
    check(hashlib.sha256(src).hexdigest() == BENCHMARK, "Wrong benchmark source")


def verify(data, git):
    if git:
        check_counts()
    return cli.audit_rows(data, git, suites(), metadata(), 16)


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
