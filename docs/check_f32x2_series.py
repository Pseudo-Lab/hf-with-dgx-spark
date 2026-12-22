"""Audit an SBSA ptxas series using the unchanged six-operand PTX example.

The recorded matrix is pinned. For an independent run, pass --read with
the JSON produced by check_f32x2.py. Use --tools to additionally verify
the ptxas executable in each version-named subdirectory of a local tree.
"""

import argparse
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

import check_f32x2 as tiny

VERSIONS = {
    "13.0.48": "13.0.0",
    "13.0.88": "13.0.1",
    "13.1.80": "13.1.0",
    "13.1.115": "13.1.1",
    "13.2.51": "13.2.0",
    "13.2.78": "13.2.1",
    "13.2.86": "13.2.2",
    "13.3.33": "13.3.0",
    "13.3.73": "13.3.1",
    "13.4.59": "13.4.1",
    "13.4.92": "13.4.2",
    "13.5.37": "13.5.0",
    "13.5.79": "13.5.1",
}
DATA = tiny.RECORD.parent / "f32x2-series"
MANIFEST = "3a278483048b917792bb07e0270a055c5faa9308358d1c814497650db2312716"


def verify_tools(folder):
    src = (DATA / "tools.json").read_bytes()
    tiny.require(tiny.sha(src) == MANIFEST, "Unexpected SBSA tool list")
    tools = json.loads(src)
    tiny.require(set(tools) == set(VERSIONS), "Missing or extra binary")
    for version, rel in VERSIONS.items():
        item = tools[version]
        tiny.require(
            item["release"] == rel
            and item["archive"]
            == f"cuda_nvcc/linux-sbsa/cuda_nvcc-linux-sbsa-{version}-archive.tar.xz",
            "Wrong CUDA release",
        )
        if folder is not None:
            with (folder / version / "ptxas").open("rb") as f:
                tiny.require(
                    hashlib.file_digest(f, "sha256").hexdigest()
                    == item["binary_sha256"],
                    "Different ptxas executable for " + version,
                )


def validate(data, *, recorded):
    got = tiny.validate(data)
    wanted = {(v, f) for v in VERSIONS for f in (False, True)} | {("driver", None)}
    tiny.require(
        set(got) == wanted,
        "Expected both FMAD choices for thirteen assemblers and one JIT",
    )
    if recorded:
        first = json.loads(tiny.RECORD.read_text())
        tiny.validate(first, recorded=True)
        tiny.require(data["driver_api"] == first["driver_api"], "Different driver API")
        actual = {(row["ptxas"], row["fmad"]): row for row in data["runs"]}
        for control in first["runs"]:
            key = control["ptxas"], control["fmad"]
            row = actual[key]
            if key[0] == "13.3.33":
                # The original copy was invoked as ptxas-blackwell.
                # Reproduce the two distinct containers in verify_names.
                tiny.require(
                    row["sha256"] != control["sha256"], "Expected two binary identities"
                )
                row = dict(row, sha256=control["sha256"])
            tiny.require(row == control, "Initial controls did not repeat")
        for (v, _), outcome in got.items():
            expect = "fused" if v == "driver" or v.startswith("13.0.") else "separate"
            tiny.require(outcome == expect, "Changed paired outcome for " + v)
    return got


def verify_names(folder, data):
    """Isolate the assembler basename without changing executable bytes."""
    paths = {"ptxas": data, "ptxas-blackwell": json.loads(tiny.RECORD.read_text())}
    with tempfile.TemporaryDirectory() as tmp:
        for flag in (False, True):
            listings = []
            for name, d in paths.items():
                tool = Path(tmp) / name
                if not tool.is_symlink():
                    tool.symlink_to((folder / "13.3.33" / "ptxas").resolve())
                dest = Path(tmp) / "result.cubin"
                subprocess.run(
                    [
                        tool,
                        "-arch=sm_121",
                        "--fmad=" + str(flag).lower(),
                        tiny.SOURCE,
                        "-o",
                        dest,
                    ],
                    check=True,
                )
                row = next(
                    r
                    for r in d["runs"]
                    if r["ptxas"] == "13.3.33" and r["fmad"] == flag
                )
                cubin = dest.read_bytes()
                tiny.require(
                    tiny.sha(cubin) == row["sha256"] and name.encode() + b"\0" in cubin,
                    "Different binary for " + name,
                )
                listings.append(
                    subprocess.check_output(["cuobjdump", "--dump-sass", dest])
                )
            tiny.require(listings[0] == listings[1], "Different disassembly")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--read", type=Path)
    p.add_argument("--tools", type=Path)
    p.add_argument(
        "--names",
        action="store_true",
        help="Rebuild recorded binaries using both assembler names",
    )
    args = p.parse_args()
    verify_tools(args.tools)
    d = json.loads((args.read or DATA / "series.json").read_text())
    result = validate(d, recorded=args.read is None)
    if args.names:
        if not args.tools or args.read:
            p.error("--names requires --tools and the default record")
        verify_names(args.tools, d)
    print("PTX JIT", result["driver", None])
    print("ptxas --fmad=false --fmad=true")
    for v in VERSIONS:
        print(v, result[v, False], result[v, True])


if __name__ == "__main__":
    main()
