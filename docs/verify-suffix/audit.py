"""Audit CPU outcomes and check workload names without loading Torch or kernel code."""

import argparse
import json
import subprocess
from hashlib import sha256

import check

ROOT = check.HERE.parents[1]
REPORT = ROOT / "reports/qwen4-gb10/gb10-01/hf-suffix.json"
DEPTHS = {
    "release": (
        "a5359c855940c071854a2c82454b8bf93a5c61ebaebe23953a6ea98af5ac2cf4",
        "1 failed, 4 passed",
    ),
    "release-patched": (
        "42e16a927d8e7927efdadae919e18c1523846a65e4cb41bfa8c361683cd8818a",
        "5 passed",
    ),
    "development": (
        "c0ae4fccaca19b752ddecc217d9f1189357f0708a96ff499390e1cabf85c2ee7",
        "1 failed, 55 passed, 5 skipped",
    ),
    "development-patched": (
        "71aeb607b42a3d6b08a8c1f3205358a2c7903c38083e8c0700a9190d20ce64d6",
        "56 passed, 5 skipped",
    ),
}


def verify(d, git=False):
    if not (
        d["revision"] == "cf290356e672e35d9bc59c151e9ef8dd535c4fc1"
        and d["release"] == "a7d7093ce2185dcc8da4c7dd11f7ed646f1f565f"
        and d["development"] == "4bba8ae1dcd4aa65b15bd0e154690f50476e1b01"
        and d["torch"] == "2.14.1+cpu"
        and d["fixture"]
        == sha256((check.MODEL / "__init__.py").read_bytes()).hexdigest()
        == "179a4d48c0155ffe5288672ac844560ab184b406ee57c692172aee9906dc6e9f"
        and d["patch"]
        == sha256(
            (check.HERE.parent / "benchmark-suffix.diff").read_bytes()
        ).hexdigest()
        == "43cf82a7d8a04903ad5cb1c1fffb5572aafcc8c32c8cb801b0ac67d146f12d32"
    ):
        raise ValueError("Different CLI revision, patch or input")
    expected = {}
    for key, (digest, tests) in DEPTHS.items():
        expected[key] = {
            "runner": digest,
            "tests": tests,
            "cases": {
                k: check.expected(k, key.endswith("-patched")) for k in check.CASES
            },
        }
    if json.dumps(expected, sort_keys=True) != json.dumps(d["cli"], sort_keys=True):
        raise ValueError("Missing, changed or misclassified benchmark")
    tables = d["packages"]
    if (
        sha256(
            json.dumps(tables, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        != "aeb9fd3b3e4bb228bc8ef76979b93d36302f62a5c9cb852b1a8f7fe506cac9f9"
    ):
        raise ValueError("Changed workload inventory")
    count = 0
    for package, rec in tables.items():
        if git:
            for name, digest in rec["scripts"].items():
                obj = f"{d['revision']}:kernels/{package}/benchmarks/{name}"
                data = subprocess.check_output(["git", "show", obj], cwd=ROOT)
                if sha256(data).hexdigest() != digest:
                    raise ValueError("Historical benchmark script changed")
        names = rec["names"]
        if names != sorted(set(names)) or any(
            "benchmark_" in n.split(".", 1)[1] for n in names
        ):
            raise ValueError(f"Name collision risk in {package}")
        count += len(names)
    return count


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--git", action="store_true")
    args = p.parse_args()
    print(
        "Checked 16 CPU cases and",
        verify(json.loads(REPORT.read_bytes()), args.git),
        "workload names",
    )
