"""Check stable 32-slot compaction with and without the ranked Rust kernel on six top-eight label tables."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median

import check_hf_focus as cli
from hf_cli_suite import Suite, check

KERNEL = "850dee097bbd575f160d0687a4bb4b54e196a04f"
BENCHMARK = "8e7baedcb42c2a18bf55276d127d04233d585f503f1b149b9d22c1afa2ccdeb5"
REPORT = cli.REPORT.with_name("hf-expert-jobs.json")
FAMILY = "Qwen4ExpertJobs."
INPUTS = {
    "g1024_common_original": "ac1aa594e34af1d666689caf50e7b37c240f77c0394267f395af702b17958776",
    "g1024_common_ranked": "ac1aa594e34af1d666689caf50e7b37c240f77c0394267f395af702b17958776",
    "g1024_spread_original": "ed94355d642463240f4c2e8ace1e8e4f454805e4862ac918cc12b42c8390608a",
    "g1024_spread_ranked": "ed94355d642463240f4c2e8ace1e8e4f454805e4862ac918cc12b42c8390608a",
    "g256_common_original": "a397f49b3dabd09d3c051d9ac0e0207f09fd1c16968eb741c7f34f0bddd79a84",
    "g256_common_ranked": "a397f49b3dabd09d3c051d9ac0e0207f09fd1c16968eb741c7f34f0bddd79a84",
    "g256_spread_original": "3bdbf55e337997df68536a611a4807da0a64c916fff683bcb2ad77043661b45b",
    "g256_spread_ranked": "3bdbf55e337997df68536a611a4807da0a64c916fff683bcb2ad77043661b45b",
    "g512_common_original": "93d6319aaa426c92c61a5a19b52267736427f7bca7202781ce7fc91763bfd7b2",
    "g512_common_ranked": "93d6319aaa426c92c61a5a19b52267736427f7bca7202781ce7fc91763bfd7b2",
    "g512_spread_original": "6cb83a618e0175cfe1481ea7a282604535f1277df4123eda48881e2769f0907c",
    "g512_spread_ranked": "6cb83a618e0175cfe1481ea7a282604535f1277df4123eda48881e2769f0907c",
}


def metadata():
    return {**cli.metadata(), "kernel": KERNEL, "benchmark": {"lowbit": BENCHMARK}}


def fields(n, pattern, ranked):
    labels = []
    for i in range(n):
        if pattern == "common":
            ids = [0, 1, 2, 3] + [4 + (11 * i + 7 * j) % 252 for j in range(4)]
        else:
            ids = [(73 * j + i * (584 + 3 * i)) % 256 for j in range(8)]
        labels.extend(ids)
    payload = bytes(labels)
    jobs = sum((payload.count(j) + 31) // 32 for j in range(256))
    return {
        "tokens": n,
        "slots": n * 8,
        "pattern": pattern,
        "jobs": jobs,
        "ranked": ranked,
        "output_elements": (248 + n // 4) * 33,
        "input_sha256": hashlib.sha256(payload).hexdigest(),
    }


def suites():
    params = {}
    for n in (256, 512, 1024):
        for pattern in ("spread", "common"):
            for mode in ("original", "ranked"):
                k = f"g{n}_{pattern}_{mode}"
                row = fields(n, pattern, mode == "ranked")
                check(INPUTS[k] == row["input_sha256"], "Different top-eight labels")
                params[FAMILY + k] = row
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


def verify(data, git):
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
