"""Check equal-input 16-step QSA replays before comparing the launch schedules."""

import argparse
import ast
import hashlib
import json
import subprocess
from pathlib import Path
from statistics import median

import check_hf_focus as cli
from hf_cli_suite import ROOT, Suite, check

KERNEL = "0e46998a9fa35742af879a79dc16de9c9e6773ab"
BENCHMARK = "d971e98f2d22b28a7fceaa7ee1beb897c06a09b3c55dafa1a21a5f096df757e7"
REPORT = cli.REPORT.with_name("hf-paired-qsa.json")
FAMILY = "Qwen4PairedQSA."
INPUTS = {
    "pair1024": "66c079d12b7e769bee0f74022ede7e69dd3c5070752b66d373fabb86e97addf2",
    "pair128": "05e337792f34edc4af3fab8f1df0a0b0af7e80d9d179f5590b7328fbcaf8f00f",
    "pair16422": "906fa6f8031065b3862b87be244a18dae0bba95bd33ab51605aae6e19f8f9616",
    "pair2049": "9bdc424877ab87096744b5eb84dc36be91c1594786eac6ad07afcc892c99a9cc",
    "pair32768": "bad5af8b3d1deaea5f01bd97da89ebb35ccd4f7de8b20f9f0f0214a870947ad9",
    "pair4111": "deada0f673ee5cf81f4618cecd6452d7ad7a9b14e684bd0bdc96552178966195",
    "pair6144": "84c33f7a3012295850c14e24ebf3b28a06855cfaadf7c44f5530f01fd97ee483",
    "pair8192": "53308eec89e5bea6280999086b7cde7da27baff29498e5884a774dba58af6d8b",
    "single1024": "66c079d12b7e769bee0f74022ede7e69dd3c5070752b66d373fabb86e97addf2",
    "single128": "05e337792f34edc4af3fab8f1df0a0b0af7e80d9d179f5590b7328fbcaf8f00f",
    "single16422": "906fa6f8031065b3862b87be244a18dae0bba95bd33ab51605aae6e19f8f9616",
    "single2049": "9bdc424877ab87096744b5eb84dc36be91c1594786eac6ad07afcc892c99a9cc",
    "single32768": "bad5af8b3d1deaea5f01bd97da89ebb35ccd4f7de8b20f9f0f0214a870947ad9",
    "single4111": "deada0f673ee5cf81f4618cecd6452d7ad7a9b14e684bd0bdc96552178966195",
    "single6144": "84c33f7a3012295850c14e24ebf3b28a06855cfaadf7c44f5530f01fd97ee483",
    "single8192": "53308eec89e5bea6280999086b7cde7da27baff29498e5884a774dba58af6d8b",
}


def metadata():
    return {**cli.metadata(), "kernel": KERNEL, "benchmark": {"attention": BENCHMARK}}


LENGTHS = (128, 1024, 2049, 4111, 6144, 8192, 16422, 32768)


def suites():
    params = {}
    for n in LENGTHS:
        dig = INPUTS["single" + str(n)]
        check(len(dig) == 64 and bytes.fromhex(dig).hex() == dig, "Invalid fixture")
        for mode in ("pair", "single"):
            case = mode + str(n)
            paired = mode == "pair"
            check(INPUTS[case] == dig, "Different verifier inputs")
            params[FAMILY + case] = {
                "keys": n,
                "capacity": 32768,
                "queries": 16,
                "query_heads": 16,
                "kv_heads": 2,
                "grid_pairs": 8 if paired else 0,
                "tile_launches": 2 if paired else 16,
                "output_elements": 65536,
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
        if isinstance(o, ast.ClassDef) and o.name == "Qwen4PairedQSA"
    ]
    (node,) = [
        o for o in cls.body if isinstance(o, ast.AnnAssign) and o.target.id == "lengths"
    ]
    check(ast.literal_eval(node.value) == LENGTHS, "Wrong lengths")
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
