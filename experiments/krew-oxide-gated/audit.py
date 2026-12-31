"""Recompute paired GB10 gate timing and verify the Qwen4 traces on CPU."""

import argparse
import hashlib
import json
import math
import re
import subprocess
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
OUT = REPO / "reports/qwen4-gb10/gb10-01"
REFERENCE = "1d9f36979c68eedb2c935db5a176d597fab6405b034a3d717c8f3789dc99a5a7"
ORDER = "ABBABAAB"
KERNEL = "73f074246424eec8ecfdc4425d1fa8a95cfceb5d"
GATES = (
    "47c501ef89e9809a77d2fc7691da16835014621c",
    "dd5aceb3f75d77a8e16e34cdc34f8c3278b68aa6",
)
CHANGES = {"compare.py", "build-local.sh"}
ARCHIVES = ("oxide-gated.json", "oxide-gated-baab.json")
LIBRARIES = (
    "da05864676ec9905eb089437c5c71c9c33666906d7761ae2a14408c1edab4b34",
    "d04cd28aa80e2ce0c7cb328eece3a97d25b80beca2a11f05001763763d7bc225",
)

PROMPTS = ("short", "code", "code", "short") * 2
ROWS = (1, 31, 32, 33, 64, 96, 128, 224, 256, 512, 1024, 1568, 8192, 27104)
GATE_FILES = (
    "Cargo.toml",
    "Cargo.lock",
    "build.toml",
    "rust-git-hashes.json",
    "src/lib.rs",
    "tvm-ffi-ext/krew_oxide_gated/__init__.py",
    "build-local.sh",
    "compare.py",
    "contract.py",
)
PACKAGES = (
    "gb10-qwen4-lowbit",
    "gb10-binary-draft",
    "gb10-qwen4-attention",
    "gb10-rmsnorm-gated",
)


def require(flag, msg):
    if not flag:
        raise ValueError(msg)


def token(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def positive(x):
    return type(x) in (float, int) and math.isfinite(x) and x > 0


def environment(env, reference, git, index):
    keys = (
        "model",
        "revision",
        "seed",
        "gpu",
        "sm",
        "torch",
        "torch_git",
        "triton",
        "cuda",
        "kernels",
        "transformers",
        "nvidia-cublas",
        "driver",
        "python",
        "arch",
        "safetensors",
        "pyarrow",
    )
    require(all(env[k] == reference[k] for k in keys), "Changed reference platform")
    require(
        env["apache_tvm_ffi"] == "0.1.14.post0"
        and re.fullmatch("[0-9a-f]{64}", env["shared_library"]),
        "Different FFI build",
    )
    require(set(env["packages"]) == set(PACKAGES), "Missing packages")
    commits = set()
    for val in env["packages"].values():
        for name in ["kernel", "kernel-builder"]:
            meta = val[name]
            require(
                meta["dirty"] is False and re.fullmatch("[0-9a-f]{40}", meta["commit"]),
                "Uncommitted package",
            )
        commits.add(val["kernel"]["commit"])
    require(
        commits == {KERNEL}
        and all(
            val["kernel-builder"]["commit"]
            == "a7d7093ce2185dcc8da4c7dd11f7ed646f1f565f"
            for val in env["packages"].values()
        ),
        "Inconsistent package sources",
    )
    require(re.fullmatch("[0-9a-f]{40}", env["commit"]), "Uncommitted candidate")
    files = GATE_FILES + (("rustc-remap.sh",) if index else ())
    require(
        {Path(src).name for src in files} == env["sources"].keys(),
        "Missing gate inputs",
    )
    for path in files:
        h = env["sources"][Path(path).name]
        require(re.fullmatch("[0-9a-f]{64}", h), "Source hash")
        if git:
            item = (HERE / path).relative_to(REPO)
            v = subprocess.check_output(
                ["git", "show", f"{env['commit']}:{item}"], cwd=REPO
            )
            require(hashlib.sha256(v).hexdigest() == h, f"Changed {path}")
    if git:
        for name in PACKAGES:
            subprocess.run(
                [
                    "git",
                    "cat-file",
                    "-e",
                    f"{next(iter(commits))}:kernels/{name}/build.toml",
                ],
                cwd=REPO,
                check=True,
            )


def operator(op):
    require(
        (op["directed"], op["guards"], op["replays"], op["pairs"])
        == (655360, 23, 128, 16),
        "Operator coverage",
    )
    table = []
    for n, r in zip(ROWS, op["timings"], strict=True):
        a, b = r["triton"], r["oxide"]
        require(
            r["rows"] == n
            and len(a) == len(b) == 16
            and all(positive(v) for v in a + b),
            "Wrong CUDA samples",
        )
        pairs = [x / y for x, y in zip(a, b, strict=True)]
        table.append(
            {
                "rows": n,
                "triton_us": median(a),
                "oxide_us": median(b),
                "paired_ratio": median(pairs),
                "wins": sum(v > 1 for v in pairs),
            }
        )
    return table


def throughput(rows, name):
    selected = [r for r in rows if r["case"] == name or name == "both"]
    size = len(selected)
    return {
        "n": size,
        "decode": size / sum(1 / r["decode_tok_s"] for r in selected),
        "wall": 128000 * size / sum(r["total_ms"] for r in selected),
        "ttft_ms": median(r["ttft_ms"] for r in selected),
    }


def model(runs, decisions, ref):
    proof = token(ref)
    ids = {k: token(v["output"]) for k, v in ref.items()}
    screened = {k: token([v["output"], v["cache"]]) for k, v in ref.items()}
    require(ref.keys() == decisions.keys() == {"short", "code"}, "Missing cases")
    for key, (w, d, h) in decisions.items():
        require(
            (len(w), sum(h), sum(d))
            == {"short": (46, 81, 135), "code": (47, 79, 134)}[key],
            "Unexpected draft schedule",
        )
        require(
            1 <= len(w) == len(d) == len(h)
            and all(
                type(x) is int
                and type(y) is int
                and type(z) is int
                and 0 <= z <= x <= y <= 7
                and x > 0
                and y - x <= 1
                for x, y, z in zip(w, d, h, strict=True)
            )
            and len(w) + sum(h) in (126, 127),
            "Unaccounted MTP output",
        )
    calls = None
    buckets = {"A": [], "B": []}
    for method, run in zip(ORDER, runs, strict=True):
        require(
            run["method"] == method
            and run["trace"] == proof
            and run["screened"] == screened,
            "Original IDs, scores or cache changed",
        )
        counts = run["launches"]
        require(
            all(type(v) is int and v > 0 and v % 30 == 0 for v in counts.values())
            and all(counts.get(f"capture-{32 * d}", 0) >= 30 for d in range(1, 9))
            and all(counts.get(f"host-{32 * d}", 0) >= 60 for d in (49, 847)),
            "Missing real gate dispatch",
        )
        require(
            sum(counts.get(f"capture-{32 * d}", 0) for d in range(1, 9)) == 240
            and all(counts.get(f"host-{32 * d}", 0) == 60 for d in (49, 847)),
            "Unexpected call counts",
        )
        require(calls is None or counts == calls, "Different gate counts")
        calls = counts
        for name, s in zip(PROMPTS, run["samples"], strict=True):
            require(
                s["case"] == name
                and s["ids"] == ids[name]
                and s["steps"] == token(decisions[name]),
                "Unpaired prompt, IDs or proposals",
            )
            require(
                all(positive(s[k]) for k in ("ttft_ms", "total_ms", "decode_tok_s"))
                and s["total_ms"] + 1e-4 >= s["ttft_ms"] + 127000 / s["decode_tok_s"],
                "Invalid generation timing",
            )
            buckets[method].append(s)
    result = {}
    for name in ("short", "code", "both"):
        left = throughput(buckets["A"], name)
        right = throughput(buckets["B"], name)
        cross = []
        for i, j in ((0, 1), (3, 2), (5, 4), (6, 7)):
            controls = throughput(runs[i]["samples"], name)
            trial = throughput(runs[j]["samples"], name)
            cross.append([trial[k] / controls[k] for k in ("decode", "wall")])
        result[name] = {
            "triton": left,
            "oxide": right,
            "ratios": {k: right[k] / left[k] for k in ("decode", "wall")},
            "round_ratios": cross,
        }
    return result


def reference(path):
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == REFERENCE, "Wrong Qwen4 control")
    return json.loads(raw)


def check(docs, ref, git=False, archive=False):
    first, second = docs
    for i, doc in enumerate(docs):
        env = doc["env"]
        environment(env, ref, git, i if archive else 1)
        if archive:
            require(
                env["commit"] == GATES[i] and env["shared_library"] == LIBRARIES[i],
                "Different archived build",
            )
    for key, value in first["env"]["sources"].items():
        if key not in CHANGES:
            require(value == second["env"]["sources"][key], "Different kernel source")
    require(first["decisions"] == second["decisions"], "Changed MTP decisions")
    return {
        "operator": [operator(doc["operator"]) for doc in docs],
        "model": model(
            first["model"] + second["model"], first["decisions"], ref["traces"]
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=OUT)
    parser.add_argument("--git", action="store_true")
    a = parser.parse_args()
    archive = a.folder.resolve() == OUT
    if archive:
        expected = (
            "59103c689d65758e51e6035c3bdf41b121dbd1ac05fbe521aa0ee43951f3afba",
            "dbb0d80d552e35ae90d2ebd9770b945cc0e5189979412d0e3f652a963d79d2e3",
        )
        for name, digest in zip(ARCHIVES, expected, strict=True):
            require(
                hashlib.sha256((a.folder / name).read_bytes()).hexdigest() == digest,
                "Edited archive",
            )
    results = [read(a.folder / name) for name in ARCHIVES]
    print(
        json.dumps(
            check(results, reference(OUT / "lowbit/reference.json"), a.git, archive),
            indent=2,
        )
    )
