"""Exercise the installed kernels CLI or validate saved, offline decisions."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "reports/qwen4-gb10/gb10-01/hf-qsa-zero.json"
DEV = "4bba8ae1dcd4aa65b15bd0e154690f50476e1b01"
CLI = {
    "stable": "a5359c855940c071854a2c82454b8bf93a5c61ebaebe23953a6ea98af5ac2cf4",
    "stock": "c0ae4fccaca19b752ddecc217d9f1189357f0708a96ff499390e1cabf85c2ee7",
    "single": "a8d70a1106adcd336e9912781251a340be2b0501842063a08dbfde7087556ef6",
    "suite": "a8d70a1106adcd336e9912781251a340be2b0501842063a08dbfde7087556ef6",
}
KERNELS = {
    "original": (
        "3ea1b809f5583bb6261649f02ac9edc449ad98f6",
        "e68aedc648f6956121e4265881e700d2ff55dc9a31bd5a04264cad394a815dec",
    ),
    "corrected": (
        "cf425e9aa57c8485af32a0d2726d9ddf33a28f08",
        "19c84a57216ef2ae9cecf7c79734855aa3668d847421e6c385de9ff741bc86e5",
    ),
}
SOURCES = {
    "../benchmark-bitwise.diff": "a2e8d5ff1c0a08fba59414d9f6f6de0bdb6aaba2e2733f564f9b7a7800b58973",
    "benchmarks/benchmark.py": "4a697fca6bd8c06a0c6ad15437745fb585b3ef6cae3690c4b1cae30f69b0d1b5",
    "torch-universal/__init__.py": "964b7441c64eaabf3745ed7b0a9f1e76f8e4191a02b33f349087e84d030de90b",
    "torch-universal/metadata.json": "389252019c9f14ec9493453e247483ccdb725aa796728e3ecdc522e21e7ba7e2",
    "gb10.py": "80eff53740585355b7057cd71e0f82b60f4d9189ce1f64c92aa2251c7f540f4e",
}
CPU = ("omitted", "blanket", "restored")
GPU = tuple(KERNELS)
MARK = "MASKED_ZERO "
ERROR = "Verification failed for masked"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def assets(git):
    for name, digest in SOURCES.items():
        require(sha((HERE / name).read_bytes()) == digest, "Changed source " + name)
    if git:
        for rev, digest in KERNELS.values():
            asset = (
                "kernels/gb10-qwen4-attention/torch-ext/gb10_qwen4_attention/device.ptx"
            )
            raw = subprocess.check_output(["git", "show", rev + ":" + asset], cwd=ROOT)
            require(sha(raw) == digest, "Different original PTX")


def verdict(case, fixed):
    require(case in CPU + GPU, "Unknown case")
    if case in ("restored", "corrected"):
        return "verified"
    return "rejected" if fixed else "false pass"


def receipt(case, rc, out, log):
    """Only retain the fields needed to reproduce a comparison decision."""
    gpu = case in KERNELS
    markers = [
        json.loads(s[len(MARK) :]) for s in log.splitlines() if s.startswith(MARK)
    ]
    require(len(markers) == int(gpu), "Expected a single GPU diagnostic")
    result = {"status": rc, "diagnostic": markers[0] if markers else None}
    if rc:
        require(not out.strip() and ERROR in log.splitlines(), "Different CLI failure")
        result["error"] = ERROR
        return result
    doc = json.loads(out)
    if "results" in doc:
        (row,) = doc["results"]
        result.update(
            workload=row["workload"],
            verified=row["verified"],
            iterations=row["timingResults"]["iterations"],
            kernel=doc["kernelCommitSha"],
            source=doc["benchmarkScriptSha"],
            backend=doc["machineInfo"]["backend"],
            torch=doc["machineInfo"]["pytorchVersion"],
            mode="eager",
            modern=False,
        )
    else:
        require(
            doc["warmup"] == 1
            and doc["revision"] == "local"
            and doc["schema_version"] == 1
            and doc["params"]
            == (
                {"size": 2176, "mismatch": markers[0]["mismatch"]}
                if gpu
                else {"case": case}
            ),
            "Changed CLI configuration",
        )
        result.update(
            workload=doc["benchmark"] + "." + doc["workload"],
            verified=doc["verified"],
            iterations=doc["iterations"],
            kernel=doc["kernel_sha"],
            source=doc["benchmark_sha"],
            backend=doc["backend"],
            torch=doc["torch_version"],
            mode=doc["timing_mode"],
            modern=True,
        )
    return result


def decision(case, row, fixed, *, version=None):
    gpu = case in KERNELS
    require(type(row["status"]) is int, "Expected a CLI exit code")
    sign = row["diagnostic"]
    if gpu:
        require(
            isinstance(sign["input"], list)
            and len(sign["input"]) == 4
            and len(set(sign["input"])) == 4
            and type(sign["elements"]) is int
            and sign["elements"] == 2176 * 16 * 256,
            "Wrong test extent",
        )
        for digest in [*sign["input"], sign["reference"], sign["measured"]]:
            require(
                len(digest) == 64 and len(bytes.fromhex(digest)) == 32,
                "Bad tensor digest",
            )
        different = case == "original"
        require(
            type(sign["mismatch"]) is int
            and 0 <= sign["mismatch"] <= sign["elements"] - 128 * 16 * 256
            and (sign["mismatch"] > 0) == different
            and (sign["reference"] != sign["measured"]) == different
            and type(sign["trailing_negative_zero"]) is int
            and 0 < sign["trailing_negative_zero"] <= 128 * 16 * 256,
            "Zero controls did not separate the two kernels",
        )
    else:
        require(sign is None, "Unexpected device trace")
    expected = verdict(case, fixed)
    if expected == "rejected":
        require(
            row == {"status": 1, "error": ERROR, "diagnostic": sign},
            "Missing verification rejection",
        )
        return expected
    require(
        row["status"] == 0 and row.get("verified") is True and "error" not in row,
        "Not verified",
    )
    expect_kernel = KERNELS[case][0] if gpu else SOURCES["torch-universal/__init__.py"]
    require(
        row["workload"] == ("MaskedZero.masked" if gpu else "SignedZero.masked")
        and type(row["iterations"]) is int
        and row["iterations"] == 2
        and len(row["kernel"]) >= 7
        and expect_kernel.startswith(row["kernel"])
        and row["source"] == SOURCES["gb10.py" if gpu else "benchmarks/benchmark.py"],
        "Unexpected workload or source",
    )
    if version is not None:
        require(row["modern"] is (version != "stable"), "Wrong CLI format")
        require(
            row["mode"] == ("cuda_graph" if gpu and version != "stable" else "eager"),
            "Changed capture mode",
        )
        require(
            (row["backend"], row["torch"])
            == (("CUDA 13.0", "2.14.1+cu130") if gpu else ("CPU", "2.14.1+cpu")),
            "Unexpected platform",
        )
    return expected


def run_cli(folder, case, fixed):
    env = {
        **os.environ,
        "HF_HUB_OFFLINE": "1",
        "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "ZERO_CASE": case,
    }
    for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_TOKEN_PATH", "LOCAL_KERNELS"):
        env.pop(key, None)
    p = subprocess.run(
        [
            "kernels",
            "benchmark",
            "./" + folder.name,
            "--warmup",
            "1",
            "--iterations",
            "2",
            "--json",
        ],
        cwd=folder.parent,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    result = receipt(case, p.returncode, p.stdout, p.stderr)
    print(case, decision(case, result, fixed))
    return result


def both(gpu):
    original, corrected = (gpu[k]["diagnostic"] for k in GPU)
    require(
        all(
            original[k] == corrected[k]
            for k in ("input", "reference", "trailing_negative_zero", "elements")
        ),
        "Mismatched inputs or SDPA",
    )


def live(packages, fixed):
    if packages is None:
        for case in CPU:
            run_cli(HERE, case, fixed)
        return
    results = {}
    for path, case in zip(packages, GPU, strict=True):
        require(
            sha((path / "torch-cuda/device.ptx").read_bytes()) == KERNELS[case][1],
            "Wrong build",
        )
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp) / "package"
            shutil.copytree(path, folder)
            shutil.copyfile(HERE / "gb10.py", folder / "benchmarks/benchmark.py")
            results[case] = run_cli(folder, case, fixed)
    both(results)


def archive(folder):
    rows = {}
    for version in CLI:
        rows[version] = {}
        for case in CPU + GPU:
            path = folder / ("gpu" if case in GPU else "cpu") / version / case
            rows[version][case] = receipt(
                case,
                int((path / "rc").read_text()),
                (path / "out").read_text(),
                (path / "log").read_text(),
            )
    return {
        "upstream": DEV,
        "runner_sha256": CLI,
        "sources": SOURCES,
        "decisions": rows,
    }


def verify(report):
    require(
        report["upstream"] == DEV
        and report["runner_sha256"] == CLI
        and report["sources"] == SOURCES,
        "Different reference",
    )
    all_rows = report["decisions"]
    require(all_rows.keys() == CLI.keys(), "Unknown runner")
    outcomes = {}
    original = all_rows["stable"]["original"]["diagnostic"]
    require(
        original["mismatch"] == 90 and original["trailing_negative_zero"] == 132546,
        "Unexpected archived zero counts",
    )
    for version, records in all_rows.items():
        require(set(records) == set(CPU + GPU), "Incomplete capture")
        both(records)
        outcomes[version] = [
            decision(k, records[k], version in ("single", "suite"), version=version)
            for k in CPU + GPU
        ]
        require(
            all(
                records[k]["diagnostic"] == all_rows["stable"][k]["diagnostic"]
                for k in GPU
            ),
            "Different comparison tensors",
        )
    return outcomes


def main():
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--live", action="store_true")
    g.add_argument("--capture", type=Path)
    p.add_argument("--fixed", action="store_true")
    p.add_argument(
        "--packages", nargs=2, type=Path, metavar=("OLD_BUILD", "FIXED_BUILD")
    )
    p.add_argument("--git", action="store_true")
    p.add_argument("--output", type=Path, default=OUT)
    a = p.parse_args()
    assets(a.git)
    if a.live:
        live(a.packages, a.fixed)
        return
    if a.fixed or a.packages:
        p.error("--fixed and --packages require --live")
    data = archive(a.capture) if a.capture else json.loads(a.output.read_text())
    print(verify(data))
    if a.capture:
        a.output.write_text(
            json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    main()
