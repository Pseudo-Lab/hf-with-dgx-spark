"""Recompute script hashes and the order-dependent outcomes without Torch or a GPU."""

import argparse
import json
import subprocess
from base64 import b64encode
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import check

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "reports/qwen4-gb10/gb10-01/hf-workloads.json"
REVISION = "f6e661e7dd3f8f2afa8e02e87b6d762b4b32388c"
COUNTS = {
    "gb10-rmsnorm-gated": 2,
    "gb10-binary-draft": 22,
    "gb10-qwen4-attention": 36,
    "gb10-qwen4-lowbit": 119,
}
RUNNERS = {
    "release": "a5359c855940c071854a2c82454b8bf93a5c61ebaebe23953a6ea98af5ac2cf4",
    "release-patched": "9abbbbf8f0e9a1c7ba48f705aad79a5eb568118498158cb7cd5f1b9fd60b2da8",
    "development": "c0ae4fccaca19b752ddecc217d9f1189357f0708a96ff499390e1cabf85c2ee7",
    "development-patched": "ce2c77fabc3d97fb4de608bdeb53731d5a587b404b339210c5579124aec51465",
}
PATCH = "be57226c278f59ec8e8684314ecdb342da56ac434fbd3bca545af33c9228250d"


def require(value, message):
    if not value:
        raise ValueError(message)


def expected(fixed):
    a = ["Panel.rows", None]
    b = ["Panel.rows", True]
    cases = {
        "a": [a],
        "b": [b],
        "ab": "rejected" if fixed else [b],
        "ba": "rejected" if fixed else [a],
        "rename-class": [["Gate.rows", True], a],
        "rename-method": [a, ["Panel.step", True]],
    }
    result = {}
    with TemporaryDirectory() as d:
        for case, response in cases.items():
            digest, count = check.scripts(Path(d) / case, case)
            result[case] = {
                "scripts": count,
                "sha256": digest,
                "status": int(response == "rejected"),
                "result": response,
            }
    return result


def audit(report, git):
    require(
        report["runners"] == RUNNERS and report["revision"] == REVISION,
        "Different runners or packages",
    )
    require(
        sha256((check.HERE.parent / "benchmark-names.diff").read_bytes()).hexdigest()
        == report["patch"]
        == PATCH,
        "Different fix",
    )
    folder = check.HERE / "torch-universal"
    meta = json.loads((folder / "metadata.json").read_bytes())
    h = sha256((folder / "__init__.py").read_bytes())
    require(
        meta["id"] == "_verify_names_agnostic_179a4d4"
        and h.hexdigest().startswith("179a4d4")
        and meta["digest"]
        == {
            "algorithm": "sha256",
            "files": {"__init__.py": b64encode(h.digest()).decode()},
        },
        "Different kernel fixture",
    )
    outcomes = {k: expected(k.endswith("-patched")) for k in RUNNERS}
    require(
        json.dumps(outcomes, sort_keys=True)
        == json.dumps(report["results"], sort_keys=True),
        "CLI result or script order changed",
    )
    packages = report["packages"]
    require(packages.keys() == COUNTS.keys(), "Missing inventory")
    for package, count in COUNTS.items():
        data = packages[package]
        tasks = data["workloads"]
        require(
            len(tasks) == count and data["scripts"].keys() == {"benchmark.py"},
            "Wrong script count",
        )
        for name, row in tasks.items():
            require(
                name.count(".") == 1
                and row["script"] == "benchmark.py"
                and row["has_reference"] is True,
                "Missing reference or origin",
            )
        if git:
            path = f"kernels/{package}/benchmarks/benchmark.py"
            raw = subprocess.check_output(
                ["git", "show", REVISION + ":" + path], cwd=ROOT
            )
            require(
                sha256(raw).hexdigest() == data["scripts"]["benchmark.py"],
                "Wrong measured script",
            )
    inventory = json.dumps(packages, sort_keys=True, indent=2) + "\n"
    require(
        sha256(inventory.encode()).hexdigest()
        == "a1580f8999461bbe6838d3c88b44f251d0a0ad91c914c525a41b748e7b011f5e",
        "Inventory changed",
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--git", action="store_true")
    args = cli.parse_args()
    audit(json.loads(REPORT.read_bytes()), args.git)
    print("Verified 24 CPU invocations and 179 named KREW workloads.")
