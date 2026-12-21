"""Offline validation of isolated Qwen 4 expert replays. Standard library only."""

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT / "reports" / "qwen4-gb10" / "gb10-01"
DEFAULT = DATA / "mx-expert.json"
ROWS = 1024
LAYERS = (0, 15, 39)
CASES = {"8192-1": 8192, "pp1": 16676, "32768-table": 32257, "32768-1": 32768}
PLANS = {"native", "separate", "matched", "two_mm", "original"}
MATRIX = {"encode", "gate", "up", "down", "encode_down", "mm_up", "mm_down"}
FRONTENDS = ("torch_mx", "torch_nv")
SOURCES = (
    "replay.py",
    "driver.py",
    "torch_fp4.py",
    "codec.py",
    "device.rs",
    "Cargo.toml",
    "Cargo.lock",
    "build.sh",
)
PTX = "2edfbacf8a02b72a92f5de3904b62bf661fa9f7633f7be35480e85ba18e070ea"
CUBIN = "d23b9aae3993b8ad5b4739152360130f58898b8868cabec8f5c41397ecbcf042"
PIN = "ebe3f3bde68641d30a5b07e482f75ab9be45fbe025431bdcf3a8bd6972365760"


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def fingerprint(x):
    need(
        type(x) is str and len(x) == 64 and len(bytes.fromhex(x)) == 32,
        "Expected a full SHA-256",
    )
    return x


def finite(x):
    return type(x) in (int, float) and math.isfinite(x) and x > 0


def timings(values, names):
    need(set(values) == names, "Wrong comparison set")
    for a in values.values():
        need(len(a) == 12 and all(finite(t) for t in a), "Bad event sample")
    return {k: median(v) for k, v in values.items()}


def matrix(v, bits, n, k, available, stats):
    size = n * k * bits // 8
    w = v["weight"]
    need(w["bytes"] == size and finite(w["nse"]), "Wrong payload")
    for key in ("source", "payload", "dense"):
        fingerprint(w[key])
    for key in ("input", "payload", "scales", "dense"):
        fingerprint(v["activation"][key])
    need(finite(v["activation"]["error"]), "Bad activation error")
    for dt in ("fp32", "bf16"):
        need(
            fingerprint(v["cpu_" + dt]) == v["cuda_" + dt],
            "Mismatching projection bits",
        )
    for label in FRONTENDS:
        ctrl = v[label]
        status = ctrl["status"]
        need(
            status in ("equal", "different", "unavailable"), "Unknown torch FP4 outcome"
        )
        stats[label + "_" + status] += 1
        if status == "unavailable":
            need(set(ctrl) == {"status"}, "Bad FP4 availability")
        else:
            actual = fingerprint(ctrl["bits"])
            need(
                type(ctrl["mismatches"]) is int
                and 0 <= ctrl["mismatches"] <= ROWS * n
                and (
                    (actual == v["cpu_bf16"])
                    == (status == "equal")
                    == (ctrl["mismatches"] == 0)
                ),
                "Invalid FP4 evidence",
            )
        if status == "equal":
            available.add(label + "_" + ("up" if k == 2048 else "down"))
    return size


def check(report, anchor):
    need(
        report["ptx"] == PTX == sha(HERE / "device.ptx") and report["cubin"] == CUBIN,
        "Changed GPU build",
    )
    expected = {k: sha(HERE / k) for k in SOURCES}
    # The archived build driver ended with one additional LF.
    if (
        report["sources"].get("build.sh")
        == "cce89ab5b1ccaa92df471c38163504b19c033ce6d6395b1855af7d0f6a441410"
    ):
        expected["build.sh"] = hashlib.sha256(
            (HERE / "build.sh").read_bytes() + b"\n"
        ).hexdigest()
    need(report["sources"] == expected, "Changed implementation")
    need(
        report["inputs"] == sha(anchor) and "GB10" in report["device"],
        "Changed checkpoint replay",
    )
    fingerprint(report["table"])
    need(set(report["bits"]) == {"3", "4"}, "Missing bit width")
    points = json.loads(anchor.read_text())["operands"]
    samples = {
        f"{tokens}-{l}": row
        for key, tokens in CASES.items()
        for l, row in zip(LAYERS, points[key], strict=True)
    }
    bound = 2048 * 96 * 48
    need(bound < 2**24 and len(samples) == 12, "Invalid proof dimensions")
    results = {}
    for key in ("3", "4"):
        g = report["bits"][key]
        bits = int(key)
        need(set(g["cases"]) == set(samples), "Missing replay")
        stats = Counter()
        measurements = []
        units = []
        quality = []
        base = []
        for name, src in samples.items():
            r = g["cases"][name]
            need(
                src["rows"] == ROWS
                and r["expert"]
                == src["expert"]
                == src["counts"].index(max(src["counts"]))
                and r["up"]["activation"]["input"] == src["hashes"]["up"],
                "Unmatched sample",
            )
            need(
                fingerprint(r["hidden"]) == r["down"]["activation"]["input"],
                "Disconnected projections",
            )
            fingerprint(r["bf16_hidden"])
            fingerprint(r["bf16_down"])
            need(
                len(r["original_delta"]) == 2
                and all(
                    type(v) is int and 0 <= v <= ROWS * n
                    for v, n in zip(r["original_delta"], (512, 2048), strict=True)
                ),
                "Bad original replay",
            )
            need(
                all(finite(r[f]) for f in ("relative_hidden", "relative_output"))
                and type(r["changed"]) is int
                and 0 < r["changed"] <= ROWS * 2048,
                "Missing cross-precision differences",
            )
            active = MATRIX.copy()
            total = matrix(r["up"], bits, 1024, 2048, active, stats)
            total += matrix(r["down"], bits, 2048, 512, active, stats)
            quality.append([r["relative_hidden"], r["relative_output"], r["changed"]])
            measurements.append(timings(r["block_us"], PLANS))
            units.append(timings(r["matrix_us"], active))
            base.append(
                [
                    r["bf16_hidden"],
                    r["bf16_down"],
                    r["up"]["weight"]["source"],
                    r["down"]["weight"]["source"],
                ]
            )
        need(set(g["prefix_us"]) == {"64", "128", "512"}, "Wrong prefix set")
        if key == "3":
            saved = base
        else:
            need(saved == base, "Original controls differ between formats")
        summary = {k: median(r[k] for r in measurements) for k in sorted(PLANS)}
        rotation = timings(g["rotate_us"], PLANS)
        entry = {
            "projection_elements": ROWS * len(samples) * (2048 + 1024),
            "bytes": total,
            "fp4": dict(stats),
            "hot_us": summary,
            "wins": {
                k: sum(r["native"] < r[k] for r in measurements)
                for k in sorted(PLANS - {"native"})
            },
            "rotate_us": rotation,
            "matrix_us": {
                k: median(r[k] for r in units)
                for k in sorted(set.intersection(*(set(r) for r in units)))
            },
            "prefix_us": {n: timings(r, PLANS) for n, r in g["prefix_us"].items()},
            "baseline_mismatches": list(
                map(
                    sum,
                    zip(
                        *(t["original_delta"] for t in g["cases"].values()), strict=True
                    ),
                )
            ),
            "hidden_error": median(v[0] for v in quality),
            "output_error": median(v[1] for v in quality),
            "output_range": [min(v[1] for v in quality), max(v[1] for v in quality)],
            "changed": sum(v[2] for v in quality),
        }
        results[key] = entry
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--record", type=Path, default=DEFAULT)
    p.add_argument(
        "--anchor", type=Path, default=DATA / "hf-mx-operands" / "3-staged.json"
    )
    p.add_argument(
        "--git", action="store_true", help="Also pin the published timing file"
    )
    a = p.parse_args()
    d = check(json.loads(a.record.read_text()), a.anchor)
    if a.git:
        need(sha(a.record) == PIN, "Changed archived trial")
    print(json.dumps(d, indent=2))


if __name__ == "__main__":
    main()
