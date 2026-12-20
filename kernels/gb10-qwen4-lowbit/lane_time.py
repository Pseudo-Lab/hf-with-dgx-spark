"""Time a single CPU core running the seven-bit table fitter, including file I/O."""

import argparse
import hashlib
import json
import os
import platform
import statistics
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import evidence as ev
import walsh_fit_check as short

OUT = ev.OUT.parent / "lane-time.json"
FILES = ("fit_lanes.rs", "fit_p4.rs", "lane_time.py")
ORDER = ("scalar", "neon", "neon", "scalar")


def sequence():
    for bits in (2, 3):
        for policy in ("same128", "sign128", "walsh128"):
            order = ORDER if policy == "walsh128" else ORDER[:2]
            if bits == 3:
                order = tuple("scalar" if op == "neon" else "neon" for op in order)
            for method in order:
                yield policy + str(bits), method


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(d, ref, *, git):
    ev.check(
        d["verified"]
        == ev.fingerprint({k: v for k, v in d.items() if k != "verified"}),
        "Changed run",
    )
    ev.check(
        d["anchor"] == ref["verified"]
        and d["inputs"] == ref["inputs"]
        and d["arch"] == "aarch64"
        and d["cpu_features"]
        and type(d["core"]) is int
        and d["core"] >= 0,
        "Different fit or CPU",
    )
    ev.check(
        set(d["source"]) == set(FILES) and len(d["revision"]) == 40, "Missing revision"
    )
    for name, h in d["source"].items():
        ev.sha(h)
        if git:
            ev.check(
                short.summarize.historical(d["revision"], ev.HERE / name) == h,
                "Changed source",
            )
    result = {}
    for row, (k, m) in zip(d["trials"], sequence(), strict=True):
        ev.check((row["key"], row["method"]) == (k, m), "Changed run order")
        ev.check(type(row["ns"]) is int and row["ns"] > 0, "Invalid clock")
        ev.check(
            row["words"] == ref["sets"][k]["words"]
            and row["fit"] == ev.fingerprint(ref["sets"][k]),
            "Changed packed data or training trace",
        )
        ev.sha(row["stdout"])
        out = result.setdefault(k, {"stdout": row["stdout"], "scalar": [], "neon": []})
        ev.check(row["stdout"] == out["stdout"], "Output text mismatch")
        out[m].append(row["ns"])
    return {
        k: {
            "scalar_s": statistics.median(t["scalar"]) / 1e9,
            "neon_s": statistics.median(t["neon"]) / 1e9,
            "ratio": statistics.median(t["scalar"]) / statistics.median(t["neon"]),
        }
        for k, t in result.items()
    }


def measure(a, ref, orig):
    import lane_fit

    ev.check(len(os.sched_getaffinity(0)) == 1, "Pin one Arm core with taskset -c")
    ev.check(not a.output.exists(), "Choose a new file")

    def command(*words):
        return subprocess.check_output(words, cwd=ev.HERE, text=True).strip()

    ev.check(not command("git", "status", "--porcelain", "--", "."), "Dirty source")
    features = command("rustc", "--print", "cfg").splitlines()
    d = {
        "revision": command("git", "rev-parse", "HEAD"),
        "arch": platform.machine(),
        "core": next(iter(os.sched_getaffinity(0))),
        "cpu_features": 'target_feature="neon"' in features,
        "compiler": command("rustc", "--version"),
        "source": {k: digest(ev.HERE / k) for k in FILES},
        "anchor": ref["verified"],
        "trials": [],
    }
    ev.check(d["arch"] == "aarch64" and d["cpu_features"], "AArch64 NEON required")
    with tempfile.TemporaryDirectory(dir=a.output.parent) as tmp:
        path = Path(tmp)
        files, meta = lane_fit.prepare(a.root, path)
        d["inputs"] = meta["inputs"]
        for name in ("neon", "scalar"):
            cmd = ["rustc", "--edition=2021", "-O"]
            if name == "scalar":
                cmd += ["--cfg", "scalar_scores"]
            command(*cmd, "fit_lanes.rs", "-o", path / name)
        for b, grid in orig["grids"].items():
            levels = [v for line in grid for v in line]
            (path / b).write_bytes(struct.pack(f"<{len(levels)}H", *levels))
        for key, method in sequence():
            bits = key[-1]
            dst = path / "words.bin"
            cmd = [
                path / method,
                "refine",
                bits,
                key[:-1],
                path / bits,
                files[0],
                files[1],
                files[3],
                dst,
            ]
            begin = time.perf_counter_ns()
            raw = subprocess.check_output(cmd)
            ns = time.perf_counter_ns() - begin
            rows, levels, _, trace = lane_fit.unpack(raw.decode())
            item = {
                "rows": rows,
                "levels": levels,
                "trace": trace,
                "step": min(trace, key=lambda line: line[-1])[0],
                "words": digest(dst),
            }
            ev.check(item == ref["sets"][key], "Changed fitting result")
            d["trials"].append(
                {
                    "key": key,
                    "method": method,
                    "ns": ns,
                    "words": item["words"],
                    "fit": ev.fingerprint(item),
                    "stdout": hashlib.sha256(raw).hexdigest(),
                }
            )
            dst.unlink()
            print(key, method, round(ns / 1e9, 4), file=sys.stderr, flush=True)
    d["verified"] = ev.fingerprint(d)
    check(d, ref, git=True)
    a.output.write_text(json.dumps(d, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--root", type=Path, help="Measure on the local checkpoint before checking"
    )
    p.add_argument("--output", type=Path, default=OUT)
    p.add_argument("--reference", type=Path, default=short.EXPANDED / "fit.json")
    p.add_argument("--prior", type=Path, default=short.base.OUT / "result.json")
    p.add_argument("--git", action="store_true")
    a = p.parse_args()
    orig = ev.read(a.prior)
    ref = ev.read(a.reference)
    short.audit(ref, orig, expanded=True, git=a.git)
    if a.root:
        measure(a, ref, orig)
    print(json.dumps(check(ev.read(a.output), ref, git=a.git), indent=2))
