"""Check a full BF16 expert layer under five measured routing distributions before comparing the launch schedules."""

import argparse
import ast
import hashlib
import json
import subprocess
from pathlib import Path
from statistics import median

import check_hf_focus as cli
from hf_cli_suite import ROOT, Suite, check

KERNEL = "d855d9d45e80be9bf807a29185bfcac677753703"
BENCHMARK = "3c98f0fd5dad4aafe902aa466e2a2d63a7ae28fa6b5f0bd4be8824b475968358"
REPORT = cli.REPORT.with_name("hf-expert-prefill.json")
FAMILY = "Qwen4PrefillExperts."
INPUTS = {
    "p16676_original": "68df76fe8835f1a6586936e418949095a7a97f08ddab804dab5fa18ea3be04ac",
    "p16676_staged": "68df76fe8835f1a6586936e418949095a7a97f08ddab804dab5fa18ea3be04ac",
    "p2045_original": "42d796c522eb9977d65cfc9e98303c6cc9b82eebb532903010007eedf77de56e",
    "p2045_staged": "42d796c522eb9977d65cfc9e98303c6cc9b82eebb532903010007eedf77de56e",
    "p38_original": "fc65d58ede562a6ef01c8cc17baa03fbb0c92a684ad7fcd22b66a5c553c8d2ad",
    "p38_staged": "fc65d58ede562a6ef01c8cc17baa03fbb0c92a684ad7fcd22b66a5c553c8d2ad",
    "p8154_original": "6c34b8f9673ae8ebb3e57392be919b42b9c169b5bcc2d9ef9f51cdb7f3b816c2",
    "p8154_staged": "6c34b8f9673ae8ebb3e57392be919b42b9c169b5bcc2d9ef9f51cdb7f3b816c2",
    "p8195_original": "021b9c10a82da0baa52b1afb1bf9c9cb18d7be38eabb6a26caf0cd7c50f2aac4",
    "p8195_staged": "021b9c10a82da0baa52b1afb1bf9c9cb18d7be38eabb6a26caf0cd7c50f2aac4",
}


def metadata():
    return {**cli.metadata(), "kernel": KERNEL, "benchmark": {"lowbit": BENCHMARK}}


COUNTS = {38: 75, 2045: 195, 8154: 220, 8195: 212, 16676: 226}
KEYS = {38: "conv", 2045: "4096-table", 8154: "cut", 8195: "16384-table", 16676: "pp1"}


def params_for(n, dig, mode):
    return {
        "tokens": n,
        "rows": 8 * n,
        "layer": 17,
        "experts": COUNTS[n],
        "staged": mode == "staged",
        "output_elements": n * 2048,
        "input_sha256": dig,
    }


def suites():
    params = {}
    modes = {}
    for n in KEYS:
        part = f"p{n}"
        dig = INPUTS[part + "_original"]
        check(len(dig) == 64 and bytes.fromhex(dig).hex() == dig, "Invalid fixture")
        for mode in ("original", "staged"):
            case = part + "_" + mode
            check(INPUTS[case] == dig, "Different projection inputs")
            name = (FAMILY if n <= 8192 else "Qwen4ExtendedExperts.") + case
            params[name] = params_for(n, dig, mode)
            modes[name] = "cuda_graph" if n <= 8192 else "eager"
    check(len(INPUTS) == 10 and len(set(INPUTS.values())) == 5, "Missing fixture")
    return {
        "lowbit": Suite(
            "gb10-qwen4-lowbit", "", "", REPORT, KERNEL, BENCHMARK, {}, modes, params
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
        if isinstance(o, ast.ClassDef) and o.name == "_ExpertPrefill"
    ]
    (node,) = [
        o for o in cls.body if isinstance(o, ast.AnnAssign) and o.target.id == "counts"
    ]
    counts = ast.literal_eval(node.value)
    check(hashlib.sha256(src).hexdigest() == BENCHMARK, "Wrong benchmark source")
    check(set(counts) == set(KEYS) == set(COUNTS), "Unexpected lengths")
    root = REPORT.with_name("hf-prefill")
    for worker in (
        "1-default",
        "2-fused",
        "3-staged",
        "4-staged",
        "5-fused",
        "6-default",
    ):
        measured = json.loads((root / (worker + ".json")).read_text())["prompt"]
        for n, case in KEYS.items():
            check(
                counts[n] == measured[case]["layer17"],
                "Different BF16 routing histogram",
            )
            raw = bytes.fromhex(counts[n])
            hist = [
                int.from_bytes(raw[i : i + 2], "little") for i in range(0, len(raw), 2)
            ]
            check(
                len(raw) == 512
                and max(hist) <= n
                and sum(hist) == 8 * n
                and sum(c > 0 for c in hist) == COUNTS[n],
                "Wrong expert distribution",
            )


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
