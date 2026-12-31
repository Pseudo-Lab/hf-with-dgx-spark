"""Build the 60 development projections in isolation, or summarize their cold replays."""

import argparse
import hashlib
import json
import os
import random
import shutil
import subprocess
import tempfile
from pathlib import Path
from statistics import median

import evidence as ev

OUT = ev.OUT.parent / "byte-attention"
BINARY = "2bd68d9d3c35eff635e3820882bc79198d91394e17ec2354f7775c6ecf7474e4"
PTX = "de3ce0b3055cdedbb39b678f9d54a62b7051edbbcd445df0d7c6bd7e6e2df871"
BUILD = "d2e8254e096d22cb13523de7e0bb33f3bcfd645c"


def variants():
    for k in (2048, 4096):
        for n in range(1, 9):
            for raw in (True, False):
                kind = "raw" if raw else "vec"
                for pack in (1, 2, 8):
                    if pack > 1 and n % 2 or pack == 8 and n < 4:
                        continue
                    yield [f"byte_{kind}{pack}_{k}_{n}", k, n, raw, pack]


def build(dst):
    """Use the same source template. Never overwrite production PTX or build artifacts."""
    dst.mkdir(parents=True, exist_ok=True)
    tmp = dst / "byte.cubin"
    ev.check(not tmp.exists(), "Use a new directory for the scan")
    entries = list(variants())
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        for name in ("Cargo.toml", "Cargo.lock", "compile.sh"):
            shutil.copyfile(ev.HERE / name, root / name)
        shutil.copytree(ev.HERE / "src", root / "src")
        module = root / "src/byteproj.rs"
        template, end, tail = module.read_text().partition("entry!(byte_")
        ev.check(end and tail, "Missing projection list")
        instances = "".join(
            f"entry!({name}, {k}, {d}, {str(raw).lower()}, {p});\n"
            for name, k, d, raw, p in entries
        )
        module.write_text(template + instances)
        package = root / "torch-ext/gb10_qwen4_lowbit"
        package.mkdir(parents=True)
        subprocess.run(
            ["bash", "compile.sh"],
            cwd=root,
            env={**os.environ, "CARGO_NET_OFFLINE": "true"},
            check=True,
        )
        data = (root / "target/check.cubin").read_bytes()
        ev.check(
            hashlib.sha256((package / "device.ptx").read_bytes()).hexdigest() == PTX
            and hashlib.sha256(data).hexdigest() == BINARY,
            "Use the pinned toolkit and source",
        )
        with tmp.open("xb") as f:
            f.write(data)


def grid(k, n):
    out = {"lane": None, "signed": None}
    for name, dim, d, raw, pack in variants():
        if dim != k or not (d == n or (n > 1 and d == n + n % 2 and pack > 1)):
            continue
        for warps in (1, 2, 4, 8):
            out[f"{name}_{warps}"] = (d, pack, warps, raw)
    return out


def order(k, n):
    table = grid(k, n)
    seq = []
    rng = random.Random(2719 + k + n)
    for _ in range(4):
        group = list(table)
        rng.shuffle(group)
        seq += group
    return seq + seq[::-1]


def moments(row, k, n):
    expected = grid(k, n)
    layers = 30 if k == 2048 else 40
    ev.check(
        row["k"] == k
        and row["n"] == n
        and row["layers"] == layers
        and len(row["sha"]) == (60 if k == 2048 else 40)
        and row["order"] == ev.fingerprint(order(k, n))
        and row["us"].keys() == expected.keys(),
        "Unexpected layout, schedule or width",
    )
    for digest in row["sha"]:
        ev.sha(digest)
    result = {}
    for label, samples in row["us"].items():
        ev.check(
            len(samples) == 8
            and all(type(x) is float and ev.finite(x) and x > 0 for x in samples),
            "Invalid timing",
        )
        result[label] = median(samples)

    def best(raw):
        key = min(
            (a for a, c in expected.items() if c and c[3] is raw),
            key=lambda a: (result[a], a),
        )
        width, size, warps, _ = expected[key]
        return {
            "name": key,
            "width": width,
            "pack": size,
            "warps": warps,
            "us": result[key],
        }

    return {
        "lane_us": result["lane"],
        "signed_us": result["signed"],
        "projections": len(expected),
        "raw": best(True),
        "vector": best(False),
    }


def audit(d, panel):
    ev.check(
        d["verified"]
        == ev.fingerprint({k: v for k, v in d.items() if k != "verified"}),
        "Scan changed",
    )
    prior = ev.read(panel / "packed-tiles/ring-mid.json")
    driver = Path(__file__).with_name("byte_scan_run.py")
    ev.check(
        d["driver"] == hashlib.sha256(driver.read_bytes()).hexdigest()
        and d["cache"] == prior["cache"]
        and d["cubin"] == BINARY
        and d["build"].keys() == prior["build"].keys()
        and all(
            meta["kernel"] == {"commit": BUILD, "dirty": False}
            and meta["kernel-builder"] == prior["build"][name]["kernel-builder"]
            for name, meta in d["build"].items()
        ),
        "Unexpected build or W3 weights",
    )
    signed = ev.read(panel / "signed-w3/ring-mid.json")
    ref = {(r["k"], r["width"]): r["hashes"] for r in signed["signed"]["cold"]}
    keys = ((k, n) for k in (2048, 4096) for n in range(1, 9))
    out = {}
    for (k, n), row in zip(keys, d["rows"], strict=True):
        out[f"{k}-{n}"] = moments(row, k, n)
        if (k, n) in ref:
            ev.check(row["sha"] == ref[k, n], "Different reference output")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path, nargs="?", default=OUT)
    ap.add_argument("--panel", type=Path, default=ev.OUT.parent)
    ap.add_argument("--write", action="store_true")
    ap.add_argument(
        "--build",
        type=Path,
        metavar="DIR",
        help="Build a temporary diagnostic image with the pinned toolchain and source",
    )
    opt = ap.parse_args()
    if opt.build is not None:
        build(opt.build)
        return
    out = audit(ev.read(opt.folder / "pilot.json"), opt.panel)
    dst = opt.folder / "plans.json"
    raw = json.dumps(out, indent=2, allow_nan=False) + "\n"
    if opt.write:
        dst.write_text(raw)
    ev.check(raw == dst.read_text(), "Changed plans")
    for key, r in out.items():
        print(key, r["raw"]["name"], r["raw"]["us"], r["lane_us"], r["signed_us"])


if __name__ == "__main__":
    main()
