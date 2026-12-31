"""Check lossless 32- to 512-position PLE projections before comparing the launch schedules."""

import argparse
import ast
import hashlib
import json
import subprocess
from pathlib import Path
from statistics import median

import check_hf_focus as cli
from hf_cli_suite import ROOT, Suite, check

KERNEL = "3255d0d05d933385263e3790bf737ce6843ecfbd"
BENCHMARK = "019def884f8e38a3036829287ac2221d6be8697f5459996d39323dac88b29783"
REPORT = cli.REPORT.with_name("hf-ple-panel.json")
FAMILY = "Qwen4PLEPanel."
INPUTS = {
    "ple128_linked": "354f9def33b7fca738efafb1908706c8d9d3c52900c80150dfc06ac630afaab8",
    "ple128_split": "354f9def33b7fca738efafb1908706c8d9d3c52900c80150dfc06ac630afaab8",
    "ple256_linked": "10f3b15768fa450ec6bd7b325572f9e51a04d464835377defb63d6c557c83345",
    "ple256_split": "10f3b15768fa450ec6bd7b325572f9e51a04d464835377defb63d6c557c83345",
    "ple32_linked": "140e42c207de78410b22a23805c2ac99864f883059d11d03ab0141a58d0e3d48",
    "ple32_split": "140e42c207de78410b22a23805c2ac99864f883059d11d03ab0141a58d0e3d48",
    "ple512_linked": "dc31ae5f440ec2c5b319fb6d7e2c04079923cb85e8c2da350035dd1e80a7c3da",
    "ple512_split": "dc31ae5f440ec2c5b319fb6d7e2c04079923cb85e8c2da350035dd1e80a7c3da",
    "ple64_linked": "9ebd99bbb771a3c8e1c356cd8500b56308690376b791ea365c567db2cb18a58a",
    "ple64_split": "9ebd99bbb771a3c8e1c356cd8500b56308690376b791ea365c567db2cb18a58a",
}


def metadata():
    return {**cli.metadata(), "kernel": KERNEL, "benchmark": {"lowbit": BENCHMARK}}


SHAPES = (
    ("ple32", 2048, 10240, 32),
    ("ple64", 2048, 10240, 64),
    ("ple128", 2048, 10240, 128),
    ("ple256", 2048, 10240, 256),
    ("ple512", 2048, 10240, 512),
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
    check(len(INPUTS) == 10 and len(set(INPUTS.values())) == 5, "Missing fixture")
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
        if isinstance(o, ast.ClassDef) and o.name == "Qwen4PLEPanel"
    ]
    (node,) = [
        o for o in cls.body if isinstance(o, ast.AnnAssign) and o.target.id == "shapes"
    ]
    check(ast.literal_eval(node.value) == SHAPES, "Wrong shapes")
    check(hashlib.sha256(src).hexdigest() == BENCHMARK, "Wrong benchmark source")


def verify(data, git):
    if git:
        check_counts()
    return cli.audit_rows(data, git, suites(), metadata(), 10)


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
