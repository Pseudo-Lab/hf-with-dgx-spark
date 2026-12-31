"""Compare full byte records for speculative DeltaNet commits via the HF CLI."""

import argparse
import ast
import json
import subprocess
from pathlib import Path
from statistics import median

import check_hf_focus as cli
from hf_cli_suite import ROOT, Suite, check

KERNEL = "c98beeafce508ac94e1f8858233aa275e90cdd20"
BENCHMARK = "cd8a9fc00a5c008992ea5c7c4b18a5c902610ab2a38c339cf13f65aaed90a878"
REPORT = cli.REPORT.with_name("hf-window-commit.json")
FAMILY = "Qwen4WindowCommit."
INPUTS = {
    "8": "fecec03cf456c13a6961f45f2af163c07dc1e38b08b38d8e98f80e66905b8354",
    "4": "7fd6587a48c1695fe5898ccc9e5802b45502246b26969649eed8416772c7247b",
}


def metadata():
    return {**cli.metadata(), "kernel": KERNEL, "benchmark": {"attention": BENCHMARK}}


def schedules():
    for weight, profile in (("w3", "ring-mid"), ("bf16", "lossless-plus")):
        for batch in (4, 8):
            d = json.loads(
                (REPORT.parent / f"mtp-depth/{profile}-c{batch}.json").read_text()
            )
            runs = [q["runs"][1] for q in d["passes"] if q["mode"] == "deep"]
            check(
                d["profile"] == profile and d["width"] == batch and len(runs) == 2,
                "Wrong model",
            )
            values = []
            for item in runs:
                check(item["name"] == f"pp512-p{batch}-r1.jsonl", "Unexpected prompt")
                values.append([int(x[0]) for x in item["commits"][:10]])
            check(values[0] == values[1] and len(values[0]) == 10, "Changed acceptance")
            yield f"{weight}_c{batch}", tuple(values[0])


def suites():
    params = {}
    for key, takes in schedules():
        n = 8 if key.endswith("4") else 4
        digest = INPUTS[str(n)]
        check(
            len(digest) == 64
            and bytes.fromhex(digest).hex() == digest
            and 1 <= min(takes) < max(takes) == n,
            "Invalid fixture",
        )
        for buffered in (False, True):
            name = FAMILY + key + ("_buffered" if buffered else "")
            params[name] = {
                "trace": key,
                "takes": list(takes),
                "limit": (16 if n == 8 else 12) if buffered else 0,
                "rows": n,
                "layers": 30,
                "output_words": 4096 * 30 * 10 * n,
                "state_words": 15728640,
                "input_sha256": digest,
            }
    check(len(INPUTS) == len(set(INPUTS.values())) == 2, "Missing seed")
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
        if isinstance(o, ast.ClassDef) and o.name == "Qwen4WindowCommit"
    ]
    (node,) = [
        o for o in cls.body if isinstance(o, ast.AnnAssign) and o.target.id == "takes"
    ]
    check(
        ast.literal_eval(node.value) == dict(schedules()),
        "Wrong committed prefix lengths",
    )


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
    for root in dict(schedules()):
        left, right = (times[FAMILY + root + suffix] for suffix in ("", "_buffered"))
        print(
            root,
            round(median(left), 3),
            round(median(right), 3),
            [round(x / y, 4) for x, y in zip(left, right, strict=True)],
        )


if __name__ == "__main__":
    main()
