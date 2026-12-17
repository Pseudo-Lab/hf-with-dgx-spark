"""Recalculate per-kernel CUDA time shares and check the executed graph sizes."""

import argparse
import hashlib
import json
import re
import subprocess
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
OUT = REPO / "reports/qwen4-gb10/gb10-01"
REFERENCE = "1d9f36979c68eedb2c935db5a176d597fab6405b034a3d717c8f3789dc99a5a7"
SOURCES = (
    "kernel_time.py",
    "kernel_time_check.py",
    "record.py",
    "evidence.py",
    "accelerated.py",
    "study.py",
    "accuracy.py",
)
PACKAGES = (
    "gb10-qwen4-lowbit",
    "gb10-qwen4-attention",
    "gb10-rmsnorm-gated",
    "gb10-binary-draft",
)
KERNEL_REV = "73f074246424eec8ecfdc4425d1fa8a95cfceb5d"


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def token(x):
    return hashlib.sha256(
        json.dumps(x, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def reference():
    raw = (OUT / "lowbit/reference.json").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == REFERENCE, "Wrong Qwen4 reference")
    return json.loads(raw)


def environment(env, ref, git, *, sources=SOURCES, kernel_rev=KERNEL_REV):
    for key in (
        "model",
        "revision",
        "seed",
        "gpu",
        "sm",
        "torch",
        "torch_git",
        "cuda",
        "kernels",
        "transformers",
        "nvidia-cublas",
        "triton",
        "driver",
        "python",
        "arch",
        "safetensors",
        "pyarrow",
    ):
        require(env[key] == ref[key], "Different Qwen4 environment")
    require(re.fullmatch("[0-9a-f]{40}", env["commit"]), "Invalid measurement revision")
    require(env["packages"].keys() == set(PACKAGES), "Incomplete builds")
    for name, meta in env["packages"].items():
        require(
            meta["kernel"]["dirty"] is False
            and meta["kernel"]["commit"] == kernel_rev
            and meta["kernel-builder"]["dirty"] is False
            and meta["kernel-builder"]["commit"]
            == "a7d7093ce2185dcc8da4c7dd11f7ed646f1f565f",
            "Different build",
        )
        if git:
            subprocess.run(
                ["git", "cat-file", "-e", f"{kernel_rev}:kernels/{name}/build.toml"],
                cwd=REPO,
                check=True,
            )
    require(env["sources"].keys() == set(sources), "Missing measurement inputs")
    for path, h in env["sources"].items():
        require(re.fullmatch("[0-9a-f]{64}", h), "Missing source digest")
        if git:
            key = f"{env['commit']}:{(HERE / path).relative_to(REPO)}"
            src = subprocess.check_output(["git", "show", key], cwd=REPO)
            require(hashlib.sha256(src).hexdigest() == h, "Source mismatch")


def trajectory(plan, adaptive):
    width, drafted, accept = plan
    if not adaptive:
        require(plan == [[], [], []], "Unexpected draft")
        return Counter({1: 127})
    sizes = Counter()
    remaining = 127
    for w, d, h in zip(width, drafted, accept, strict=True):
        require(
            all(type(i) is int for i in (w, d, h))
            and 0 <= h <= w <= d <= 7
            and 0 < w < remaining
            and d - w <= 1,
            "Incorrect MTP step",
        )
        sizes[((w + 2) // 2) * 2] += 1
        remaining -= h + 1
    require(remaining in (0, 1), "Wrong MTP length")
    if remaining:
        sizes[1] = 1
    return sizes


def group(name):
    if re.fullmatch("exp_((one|short|mid|long)_)?(up|down)", name):
        return "expert_" + name.split("_")[-1]
    for key in ("attn_in", "attn_out", "gate_kv"):
        if name.startswith(key + "_d"):
            return key
    if name in ("_hcproj", "_project", "_single"):
        return name[1:]
    return "other"


def counters(rec, plan, ids, classify=group):
    require(
        rec["ids"] == token(ids) and rec["plan"] == token(plan),
        "Profile changed trajectory",
    )
    counts = Counter()
    groups = Counter()
    for name, (count, ns) in rec["by_name"].items():
        require(
            re.fullmatch("[a-zA-Z_][a-zA-Z0-9_]{0,94}", name)
            and type(count) is int
            and type(ns) is int
            and count > 0
            and ns >= 0,
            "Invalid kernel record",
        )
        counts[name] = count
        groups[classify(name)] += ns
    require(
        type(rec["calls"]) is int
        and type(rec["kernel_ns"]) is int
        and counts.total() == rec["calls"] > 500
        and groups.total() == rec["kernel_ns"] > 0,
        "Wrong totals",
    )
    return counts, groups


def window(rec, plan, phase, expected, ids, name_key):
    counts, groups = counters(rec, plan, ids)
    if phase == "decode":
        steps = expected.total()
        for prefix, n in (("attn_in", 40), ("attn_out", 40), ("gate_kv", 50)):
            actual = {k: v for k, v in counts.items() if k.startswith(prefix + "_d")}
            require(
                actual == {f"{prefix}_d{size}": n * v for size, v in expected.items()},
                "Different verification sizes",
            )
        require(
            counts["exp_up"] == counts["exp_down"] == 40 * steps
            and counts["_hcproj"] == 162 * steps
            and counts["_single"] == 30 * steps
            and counts["_project"] == steps,
            "Missing decoder calls",
        )
    else:
        require(
            counts["_single"] == 30
            and counts["_project"] == 1
            and all(
                counts[f"exp_{m}_{k}"] == 40
                for k in ("up", "down")
                for m in ("one", "short", "mid")
            )
            # The 49-token control cannot route >80 assignments to
            # a single expert. Only 13 layers have one with >32.
            and (counts["exp_long_up"], counts["exp_long_down"])
            == ((0, 13) if name_key == "short" else (40, 40))
            and not counts["exp_up"]
            and not counts["exp_down"],
            "Incorrect prefill coverage",
        )
    return {
        "calls": counts.total(),
        "kernel_ms": round(groups.total() / 1e6, 4),
        "percent": {
            k: round(100 * v / groups.total(), 3) for k, v in groups.most_common()
        },
    }


def check(data, git=False):
    ref = reference()
    environment(data["env"], ref, git)
    require(data["profiles"].keys() == {"mtp7", "greedy"}, "Missing profile")
    output = []
    for tag, p in data["profiles"].items():
        require(
            p["trace"] == token(ref["traces"])
            and p["cases"].keys() == ref["traces"].keys() == {"short", "code"},
            "Changed full trace",
        )
        for name, row in p["cases"].items():
            plan = row["decisions"]
            sizes = trajectory(plan, tag == "mtp7")
            for phase in ("prefill", "decode"):
                result = window(
                    row[phase], plan, phase, sizes, ref["traces"][name]["output"], name
                )
                output.append({"method": tag, "case": name, "phase": phase, **result})
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path, nargs="?", default=OUT / "kernel-time.json")
    p.add_argument("--git", action="store_true")
    args = p.parse_args()
    raw = args.path.read_bytes()
    if args.path == OUT / "kernel-time.json":
        require(
            hashlib.sha256(raw).hexdigest()
            == "d83c5f219676ab239f40db213d44053547d78145857c32841dcf06c9d7b54d90",
            "Archived CUDA measurements changed",
        )
    result = check(json.loads(raw), args.git)
    print(json.dumps(result, indent=2))
