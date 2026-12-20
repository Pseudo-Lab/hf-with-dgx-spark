"""Reproduce the initcheck filter control on GB10 or check the saved counts offline."""

import argparse
import json
import re
import subprocess
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "init.cu"
HASH = "f288e4ca62c8fb1d44e7b90fb4b7e4cf52a7dd00fb33b2ec402c88dbcd207f60"
REPORT = HERE.parents[1] / "reports/qwen4-gb10/gb10-01/initcheck.json"
PAIR = "regex=^(sign_consumer|produce).*"
# name, filter, producer omits its last store, reported errors
CASES = (
    ("all", None, False, 0),
    ("filter", "regex=^sign.*", False, 32),
    ("pair", PAIR, False, 0),
    ("omitted", None, True, 1),
    ("signs", PAIR, True, 1),
)


def require(test):
    if not test:
        raise ValueError("Unexpected initcheck result, program or settings")


def parse(text, code):
    matched = re.findall(r"(?m)^(\d+) initialized words match$", text)
    errors = re.findall(r"(?m)^========= ERROR SUMMARY: (\d+) errors?$", text)
    require(len(matched) == len(errors) == 1)
    loads = text.count("Uninitialized __global__ memory read of size 4 bytes")
    require(text.count("at sign_consumer+") == loads)
    return [code, int(matched[0]), int(errors[0]), loads]


def collect(folder):
    nvcc = subprocess.check_output(["nvcc", "--version"], text=True)
    sanitizer = subprocess.check_output(["compute-sanitizer", "--version"], text=True)
    cuda = re.search(r"release ([0-9.]+),", nvcc)[1]
    tool = re.search(r"Version ([0-9.]+)", sanitizer)[1]
    rows = {}
    if folder is not None:
        log = (folder / "pilot.log").read_text().splitlines()
        for i, (case, *_) in enumerate(CASES):
            label, rc = log[i].split()[:2]
            require(label == case)
            rows[case] = parse((folder / (case + ".log")).read_text(), int(rc))
    else:
        with TemporaryDirectory() as tmp:
            exe = Path(tmp) / "init"
            subprocess.run(
                ["nvcc", "-O2", "-arch=sm_121", "-std=c++17", SOURCE, "-o", exe],
                check=True,
            )
            for case, pattern, omit, _ in CASES:
                args = [
                    "compute-sanitizer",
                    "--tool",
                    "initcheck",
                    "--error-exitcode",
                    "47",
                    "--report-api-errors",
                    "no",
                ]
                if pattern:
                    args += ["--kernel-name", pattern]
                args.append(exe)
                if omit:
                    args.append("omit")
                r = subprocess.run(
                    args, capture_output=True, text=True, timeout=40, check=False
                )
                rows[case] = parse(r.stdout + "\n" + r.stderr, r.returncode)
    return {"cuda": cuda, "tool": tool, "source": HASH, "results": rows}


def verify(d):
    require(sha256(SOURCE.read_bytes()).hexdigest() == HASH)
    expected = {
        name: [47 if n else 0, 31 if omit else 32, n, n] for name, _, omit, n in CASES
    }
    require(d.keys() == {"cuda", "tool", "source", "results"} and d["source"] == HASH)
    require(
        json.dumps(d["results"], sort_keys=True) == json.dumps(expected, sort_keys=True)
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    x = p.add_mutually_exclusive_group()
    x.add_argument("--capture", type=Path)
    x.add_argument("--gpu", action="store_true")
    a = p.parse_args()
    data = collect(a.capture) if a.capture or a.gpu else json.loads(REPORT.read_text())
    verify(data)
    if not a.gpu:
        require((data["cuda"], data["tool"]) == ("13.0", "2025.3.1.0"))
    print(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
