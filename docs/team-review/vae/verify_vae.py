"""Read and check archived VAE results with the standard library only."""

import argparse
import json
import math
from pathlib import Path
from statistics import median

from identity import (
    BLOBS,
    HERE,
    OPS,
    OPS_NAMES,
    ORDER,
    PEER,
    REPS,
    SIZES,
    TYPES,
    VARIANT,
    digest,
)
from vae_weights import CFG, MODEL, REV, SHA, need


def read(file):
    return json.loads(file.read_bytes())


def sha(h):
    return isinstance(h, str) and len(h) == 64 and len(bytes.fromhex(h)) == 32


def validate_setup(d):
    need(
        d["package"]
        == {"commit": PEER, "id": VARIANT, "source": BLOBS, "generated": OPS}
        and d["model"]
        == {"model": MODEL, "revision": REV, "weights": SHA, "config": CFG},
        "Wrong package or checkpoint",
    )
    need(
        d["sources"]
        == {
            k: digest(HERE / k)
            for k in ("identity.py", "vae_weights.py", "sample.py", "inputs.json")
        },
        "Replay sources changed",
    )
    need(
        d["gpu"] == "NVIDIA GB10"
        and d["sm"] == [12, 1]
        and d["tf32"] is False
        and d["versions"]
        == {
            "torch": "2.14.1+cu130",
            "kernels": "0.19.1",
            "diffusers": "0.39.0",
            "triton": "3.8.0",
            "transformers": "5.27.1",
        },
        "Wrong execution conditions",
    )
    probes = [
        [op, mode]
        for op in OPS_NAMES
        for mode in ("video", "training", "tiling", "slicing", "grad", "autocast")
    ]
    for dtype in TYPES:
        check = d["checks"][dtype]
        need(
            check["fallback"] == probes and check["values"] > 0 and sha(check["video"]),
            "Missing fallback controls",
        )


def compare(m, n):
    need(
        m["values"] == n and type(m["changed"]) is int and 0 <= m["changed"] <= n,
        "Unexpected element count",
    )
    for key in (
        "max_abs",
        "original_squares",
        "direct_sse",
        "original_sse",
        "wrapped_sse",
    ):
        need(
            type(m[key]) in (float, int) and math.isfinite(m[key]) and m[key] >= 0,
            "Invalid squared errors",
        )
    need(
        m["original_squares"] > 0
        and m["max_abs"] ** 2 <= m["direct_sse"] * (1 + 1e-12)
        and m["direct_sse"] <= m["changed"] * m["max_abs"] ** 2 * (1 + 1e-12),
        "Inconsistent maximum error",
    )
    direct = math.sqrt(m["direct_sse"] / n)
    base = math.sqrt(m["original_sse"] / n)
    wrapped = math.sqrt(m["wrapped_sse"] / n)
    need(
        abs(base - wrapped) - 1e-12 <= direct <= base + wrapped + 1e-12,
        "Inconsistent FP32 reference",
    )
    e = max(base, 1e-7)
    return {
        "values": n,
        "changed": m["changed"],
        "fraction": m["changed"] / n,
        "max_abs": m["max_abs"],
        "normalized_rmse": direct / max(math.sqrt(m["original_squares"] / n), 1e-8),
        "ratio_direct": direct / e,
        "ratio_wrapped": wrapped / e,
        "passed": direct <= 2 * e and wrapped <= 1.5 * e,
    }


def timing(sample, op):
    order = ORDER if op == "encode" else ("wrapped", "original", "original", "wrapped")
    h = sample["hashes"]
    need(
        set(h) == {"wrapped", "original", "fp32"} and all(sha(v) for v in h.values()),
        "Invalid output digest",
    )
    need(
        (h["original"] == h["wrapped"]) == (sample["comparison"]["changed"] == 0),
        "Inconsistent bit comparison",
    )
    med = {"original": [], "wrapped": []}
    for name, block in zip(order, sample["blocks"], strict=True):
        need(name == block["name"] and len(block["calls"]) == REPS, "Changed order")
        ns = []
        for dt, stamp in block["calls"]:
            need(
                type(dt) is int and dt > 0 and stamp == h[name],
                "Different timed output or clock",
            )
            ns.append(dt)
        med[name].append(median(ns))
    a, b = (med[k] for k in ("original", "wrapped"))
    return {
        "medians": med,
        "original_ms": sum(a) / 2e6,
        "wrapped_ms": sum(b) / 2e6,
        "ratio": sum(a) / sum(b),
        "reduction": 1 - sum(b) / sum(a),
        "paired": [1 - y / x for x, y in zip(a, b, strict=True)],
    }


def summarize(src):
    doc = read(src)
    validate_setup(doc)
    expected = read(HERE / "inputs.json")
    rows = []
    cases = [(b, h, w, t, o) for b, h, w in SIZES for t in TYPES for o in OPS_NAMES]
    for trial, spec, (b, h, w, t, o) in zip(doc["runs"], expected, cases, strict=True):
        need(
            trial["input"] == spec
            and (
                spec["batch"],
                spec["height"],
                spec["width"],
                spec["dtype"],
                spec["op"],
            )
            == (b, h, w, t, o)
            and sha(spec["input"])
            and spec["seed"] == 8513 * 10**9 + b * 10**7 + h * 4096 + w
            and 0 < trial["peak"] < 38 << 30,
            "Wrong input or peak",
        )
        shape = [b, 32, 1, h // 8, w // 8] if o == "encode" else [b, 3, 1, h, w]
        need(shape == spec["output_shape"], "Wrong output shape")
        rows.append(
            {
                "width": w,
                "height": h,
                "batch": b,
                "dtype": t,
                "op": o,
                "time": timing(trial, o),
                "error": compare(trial["comparison"], math.prod(shape)),
            }
        )
    return {
        "log": digest(src),
        "conditions": len(rows),
        "calls": len(rows) * 4 * REPS,
        "passed": sum(r["error"]["passed"] for r in rows),
        "same_bytes": sum(r["error"]["changed"] == 0 for r in rows),
        "max_allocated": max(r["peak"] for r in doc["runs"]),
        "rows": rows,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=HERE)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    result = summarize(args.folder / "measurements.json")
    out = args.folder / "summary.json"
    if args.write:
        with out.open("x") as f:
            f.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    need(result == read(out), "Summary does not match the record")
    print(
        result["passed"],
        "within both error limits",
        result["same_bytes"],
        "exact",
        result["calls"],
        "timed calls",
    )
