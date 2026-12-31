"""Run two local benchmark scripts separately, together and in reversed order."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
CASES = ("a", "b", "ab", "ba", "rename-class", "rename-method")
ERROR = "Duplicate benchmark results in benchmark_b.py: Panel.rows"


def scripts(folder, case):
    folder.mkdir()
    a, b = [(HERE / "benchmarks" / f"benchmark_{k}.py").read_text() for k in "ab"]
    if case == "rename-class":
        b = b.replace("class Panel(", "class Gate(")
    if case == "rename-method":
        b = b.replace("benchmark_rows", "benchmark_step").replace(
            "verify_rows", "verify_step"
        )
    content = {"a": (a,), "b": (b,), "ba": (b, a)}.get(case, (a, b))
    h = hashlib.sha256()
    for k, text in zip("ab", content):
        data = text.encode()
        (folder / f"benchmark_{k}.py").write_bytes(data)
        h.update(data)
    return h.hexdigest(), len(content)


def rows(output, digest):
    parsed = json.loads(output) if '"timingResults"' in output else None
    if parsed is not None:
        if (
            parsed["kernelCommitSha"] != "179a4d4"
            or parsed["benchmarkScriptSha"] != digest
        ):
            raise ValueError("Wrong release kernel or scripts")
        return [
            (t["workload"], t.get("verified"), t["timingResults"]["iterations"])
            for t in parsed["results"]
        ]
    result = []
    for line in output.splitlines():
        t = json.loads(line)
        if (
            t["kernel_sha"] != "179a4d4"
            or t["benchmark_sha"] != digest
            or t["warmup"] != 1
            or json.dumps(t["params"])
            != json.dumps({"rows": 1 if t["verified"] is None else 2})
        ):
            raise ValueError("Wrong kernel, scripts or row count")
        result.append(
            (t["benchmark"] + "." + t["workload"], t["verified"], t["iterations"])
        )
    return result


def validate(case, fixed, digest, size, rc, output, log):
    lines = log.splitlines()
    for k in "ab"[:size]:
        if lines.count(f"Running benchmark_{k}.py...") != 1:
            raise ValueError(f"Missing execution of script {k}")
    if case in ("ab", "ba") and fixed:
        if rc != 1 or output.strip() or lines.count(ERROR) != 1:
            raise ValueError(
                f"Expected exit 1, no JSON and an explicit collision\n{log}"
            )
        return "rejected"
    if rc or ERROR in lines:
        raise ValueError(f"Unexpected CLI failure\n{log}")
    a, b = ("Panel.rows", None, 2), ("Panel.rows", True, 2)
    wanted = {
        "a": [a],
        "b": [b],
        "ab": [b],
        "ba": [a],
        "rename-class": [("Gate.rows", True, 2), a],
        "rename-method": [a, ("Panel.step", True, 2)],
    }
    actual = rows(output, digest)
    if json.dumps(sorted(actual, key=lambda r: r[0])) != json.dumps(wanted[case]):
        raise ValueError(f"Unexpected result for {case}: {actual}")
    return [[name, checked] for name, checked, _ in wanted[case]]


def run(case, fixed):
    env = {
        **os.environ,
        "HF_HUB_OFFLINE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    for key in ("LOCAL_KERNELS", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_TOKEN_PATH"):
        env.pop(key, None)
    with tempfile.TemporaryDirectory() as d:
        root = Path(d) / "verify-names"
        shutil.copytree(HERE / "torch-universal", root / "torch-universal")
        digest, count = scripts(root / "benchmarks", case)
        cmd = [
            "kernels",
            "benchmark",
            str(root),
            "--iterations",
            "2",
            "--warmup",
            "1",
            "--json",
        ]
        r = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
        result = validate(case, fixed, digest, count, r.returncode, r.stdout, r.stderr)
        return {
            "scripts": count,
            "sha256": digest,
            "status": r.returncode,
            "result": result,
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fixed", action="store_true")
    a = p.parse_args()
    print(
        json.dumps(
            {case: run(case, a.fixed) for case in CASES}, sort_keys=True, indent=2
        )
    )
