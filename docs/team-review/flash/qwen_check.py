"""Recount the unmodified Qwen4 SDPA comparisons and test all path identities."""

import argparse
import ast
import json
import math
import re
from pathlib import Path

import flash_plan as p

require = p.require
HERE = p.HERE
NAMES = ("dao_full", "tile_64x64", "tile_128x32", "tile_64x32")
BUILD = "3206dc2e1af4836deac9610ea6e4f286a8d0b64a"
MODEL = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
PROMPTS = {"short": 49, "code": 847, "extended": 2177}


def pin():
    names = {"PINS", "STACK", "BASE"}
    result = {}
    for node in ast.parse((HERE / "capture_qwen.py").read_text()).body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            k = node.targets[0].id
            if k in names:
                result[k] = ast.literal_eval(node.value)
    require(set(result) == names, "Missing original inputs")
    return result


def sha(k):
    require(
        type(k) is str and re.fullmatch("[0-9a-f]{64}", k), "Invalid tensor fingerprint"
    )


def signature(record):
    require(
        record["verified"]
        == p.digest({k: v for k, v in record.items() if k != "verified"}),
        "Changed capture or comparison",
    )


def check_build(build):
    require(
        build
        == {
            "kernel": {"dirty": False, "commit": BUILD},
            "kernel-builder": {
                "version": "0.19.1",
                "commit": "a7d7093ce2185dcc8da4c7dd11f7ed646f1f565f",
                "dirty": False,
            },
        }
        and all(v["dirty"] is False for v in build.values()),
        "Expected the pinned clean kernel and builder",
    )


def metadata(data, root):
    require(
        data["collector"] == p.sha(HERE / "qwen_tiles.py")
        and data["interfaces"] == p.INTERFACES
        and data["dao"] == p.DAO
        and data["hub"] == p.HUB
        and data["pr"] == p.FILES,
        "Changed attention path",
    )
    require(
        data["layout"] == p.methods({"shape": [256], "mask": "dense"}),
        "Changed layouts",
    )
    require(
        {k for k, v in data["layout"].items() if v["bytes"] <= p.BUDGET} == set(NAMES),
        "Wrong methods",
    )
    capture = data["capture"]
    signature(capture)
    require(
        capture["script"] == p.sha(HERE / "capture_qwen.py")
        and capture["model"] == MODEL
        and (capture["gpu"], capture["torch"], capture["cuda"])
        == ("NVIDIA GB10", "2.14.1+cu130", "13.0"),
        "Unexpected model or device",
    )
    check_build(capture["kernel"])
    pins = pin()
    for k, h in pins["PINS"].items():
        require(p.sha(root / "kernels" / k) == h, "Changed capture source")
    base = root / "reports/qwen4-gb10/gb10-01/attention/standalone.json"
    require(
        capture["sources"] == pins["PINS"]
        and capture["stack"] == pins["STACK"]
        and p.sha(base) == pins["BASE"] == capture["base"],
        "Different controls",
    )
    return json.loads(base.read_bytes())["cases"]


def count(n, limit):
    require(type(n) is int and 0 <= n <= limit, "Out-of-range count")
    return n


def real(v):
    require(type(v) in (float, int) and 0 <= v and math.isfinite(v), "Invalid error")
    return v


def result(item, target, n):
    sha(item["hash"])
    equal = item["hash"] == target
    require(
        (count(item["mismatches"], n) == 0) == equal,
        "Digest and mismatch count disagree",
    )
    real(item["fp64_relative"])
    high = real(item["max_abs"])
    require(not equal or high == 0.0, "Nonzero error for identical bytes")
    return equal


def inspect(row, meta):
    n = meta["rows"] * 16 * 256
    require(
        row["count"] == n and set(row["trials"]) == set(NAMES), "Wrong comparison size"
    )
    sha(row["fp64"])
    sha(row["lse64"])
    base = meta["tensors"]["y"]
    require(result(row["ref"], base, n), "Changed SDPA")
    for t in row["trials"].values():
        result(t, base, n)
        result(t["requested"], base, n)
        sha(t["lse"])
        real(t["lse_max"])
        require(t["replays"] == [t["hash"]] * 2, "Changed GPU replay")
        require(
            (count(t["between_modes"], n) == 0)
            == (t["hash"] == t["requested"]["hash"]),
            "Modes inconsistent",
        )
        require(
            (count(t["from_dao"], n) == 0)
            == (t["hash"] == row["trials"]["dao_full"]["hash"]),
            "Dao count inconsistent",
        )


def record(meta, n, i):
    pre = i < 10
    keys = n if pre else n + 1
    rows = n if pre else 1
    require(
        meta["layer"] == 3 + 4 * (i % 10)
        and meta["phase"] == ("prefill" if pre else "decode")
        and meta["keys"] == keys
        and meta["rows"] == rows,
        "Different SDPA signature",
    )
    sha(meta["mask"])
    v = count(meta["visible"], rows * keys)
    require(v > 0, "Empty query")
    if pre:
        delta = count(meta["different_mask"], n * n)
        require(v + delta == n * (n + 1) // 2, "Mask added future keys")
        if delta:
            require("tensors" not in meta, "Dense path used on sparse prompt")
            return False
    else:
        sha(meta["indices"])
        sha(meta["compact"])
        require(
            meta["gb10"] == meta["tensors"]["y"], "Original dedicated decoder differs"
        )
        require(
            (count(meta["compact_changes"], 4096) == 0)
            == (meta["compact"] == meta["gb10"]),
            "Wrong compacted SDPA count",
        )
    require(set(meta["tensors"]) == set("qkvy"), "Missing tensors")
    for h in meta["tensors"].values():
        sha(h)
    return True


def aggregate(rows):
    def stats(k):
        trials = [r["trials"][k] for r in rows]

        def op(key):
            return sum(t[key] for t in trials)

        return {
            "identical": sum(t["mismatches"] == 0 for t in trials),
            "errors": op("mismatches"),
            "different_modes": op("between_modes"),
            "different_dao": op("from_dao"),
            "max_error": max(t["max_abs"] for t in trials),
            "max_relative": max(t["fp64_relative"] for t in trials),
            "max_lse": max(t["lse_max"] for t in trials),
        }

    def matches(a, b):
        return {
            name: sum(r["trials"][a][key] == r["trials"][b][key] for r in rows)
            for name, key in (("y", "hash"), ("lse", "lse"))
        }

    if not rows:
        return {"n": 0}
    return {
        "n": len(rows),
        "elements": sum(r["count"] for r in rows),
        "sdpa_max_relative": max(r["ref"]["fp64_relative"] for r in rows),
        "methods": {k: stats(k) for k in NAMES},
        "pairs": {
            "dao_vs_64": matches("dao_full", "tile_64x64"),
            "height": matches("tile_128x32", "tile_64x32"),
            "width": matches("tile_64x64", "tile_64x32"),
        },
    }


def summarize(data, root):
    signature(data)
    base = metadata(data, root)
    samples = data["capture"]["cases"]
    require(list(samples) == list(PROMPTS), "Changed list")
    expected = []
    compact = []
    input_hashes = set()
    for name, n in PROMPTS.items():
        sample = samples[name]
        sha(sample["input"])
        input_hashes.add(sample["input"])
        require(sample["n"] == n and len(sample["layers"]) == 20, "Missing layer")
        answer = sample["control"]
        sha(answer["logits"])
        require(
            len(answer["ids"]) == 2
            and all(type(t) is int and 0 <= t < 248320 for t in answer["ids"]),
            "Invalid ID",
        )
        require(answer == sample["observed"], "Generation changed")
        if name != "extended":
            require(
                answer["ids"] == base[name]["audit"]["baseline"]["ids"][:2],
                "Different answer",
            )
        for i, meta in enumerate(sample["layers"]):
            if record(meta, n, i):
                expected.append((name, i, meta))
            if i >= 10:
                compact.append(meta)
    require(len(input_hashes) == len(samples), "Repeated prompt")
    rows = data["rows"]
    for r, (name, i, m) in zip(rows, expected, strict=True):
        require(r["case"] == name and r["slot"] == i, "Reordered or incomplete rows")
        inspect(r, m)
    return {
        "verified": data["verified"],
        "all": aggregate(rows),
        "prefill": aggregate([r for r in rows if r["slot"] < 10]),
        "decode": aggregate([r for r in rows if r["slot"] >= 10]),
        "compact_same": sum(c["compact_changes"] == 0 for c in compact),
        "compact_changed": sum(c["compact_changes"] for c in compact),
        "by_case": {
            k: {
                phase: aggregate(
                    [
                        r
                        for r in rows
                        if r["case"] == k and (r["slot"] < 10) == (phase == "prefill")
                    ]
                )
                for phase in ("prefill", "decode")
            }
            for k in PROMPTS
        },
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--folder", type=Path, default=HERE)
    cli.add_argument("--root", type=Path, default=HERE.parents[2])
    cli.add_argument("--write", action="store_true")
    a = cli.parse_args()
    d = summarize(json.loads((a.folder / "qwen-tiles.json").read_bytes()), a.root)
    out = a.folder / "qwen-tiles-summary.json"
    if a.write:
        out.write_text(
            json.dumps(d, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        )
    require(p.digest(d) == p.digest(json.loads(out.read_bytes())), "Changed report")
    print(
        d["all"]["n"],
        d["all"]["elements"],
        [(k, v["identical"]) for k, v in d["all"]["methods"].items()],
    )
