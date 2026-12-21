"""Audit fixed-cohort prompt projection trials on paired DGPP HTTP streams."""

import argparse
import json
import statistics
import subprocess
from pathlib import Path

import dgpp_http_check as http
import evidence as ev
import retrieval_check
import search_check
import spark_http_check as client

OUT = ev.OUT.parent / "dgpp-prompts"
SOURCE = http.SOURCE | {"dgpp_prompt_run.py", "dgpp_prompt_check.py"}
JOBS = ("prompt_projection", "prompt_qkv_z", "prompt_cut", "prompt_chunk")
HTTP = ("base", "shared4", "shared8")
WARM = tuple((mode, 0) for mode in HTTP)
ORDER = tuple(
    (mode, idx)
    for j, idx in enumerate((0, 1, 1, 0))
    for mode in (HTTP if j % 2 == 0 else HTTP[::-1])
)
REPEATS = 3
BASE = "0581f4331c6a7584fab48b649329241f91c9a4d1"
check = ev.check


def plans(profile):
    check(profile in http.PROFILES, "Unsupported model")
    return ("base", "group8", "cut4", "cut8", "shared4", "shared8")


def plan(profile, name):
    check(name in plans(profile), "Unknown prompt mode")
    if name in ("base", "group8"):
        return (4 if name == "base" else 8, None)
    prefix = "" if profile == http.slots.W3 else "bf16-"
    mode = "chunk" if name in HTTP else "cut"
    return (4 if name.endswith("4") else 8, prefix + mode)


def jobs(profile, name):
    width, mode = plan(profile, name)
    if not mode:
        return {}
    n = 8 // width
    d = {"prompt_projection": 40 * n, "prompt_qkv_z": 30 * n, "prompt_cut": 30 * n}
    if mode.endswith("chunk"):
        d["prompt_chunk"] = 30 * n
    return d


def reference(root, profile, git):
    old = http.reference(root, profile, git)
    server = ev.read(root / "dgpp-http" / (profile + ".json"))
    result = http.audit(server, old, git)
    check(
        result == ev.read(root / "dgpp-http" / "summary.json")[profile],
        "Wrong independent HTTP reference",
    )
    check(
        all(65 <= n <= 128 for n, _ in http.slots.REQUESTS.values()),
        "Missing two-chunk prompt",
    )
    return old


def provenance(d, old, git):
    retrieval_check.provenance(d, old, SOURCE, git, builds=search_check.BUILDS)
    check(
        d["profile"] == old["profile"]
        and d["parent"] == old["verified"]
        and d["config"] == old["config"]
        and d["graph"] == old["graph"]
        and type(d["peak"]) is int
        and 0 < d["peak"] < 95 << 30,
        "Different decode setup",
    )
    check(
        all(d["sources"][k] == v for k, v in old["sources"].items()),
        "Different scoring or prompt source",
    )
    commits = {meta["kernel"]["commit"] for meta in d["build"].values()}
    check(
        len(commits) == 1
        and all(
            d["build"][name]["kernel-builder"] == val["kernel-builder"]
            for name, val in old["build"].items()
        ),
        "Different build",
    )
    if git:
        commit = next(iter(commits))
        subprocess.run(
            ["git", "merge-base", "--is-ancestor", BASE, commit],
            check=True,
            cwd=ev.HERE,
        )
        names = subprocess.check_output(
            [
                "git",
                "diff",
                "--no-renames",
                "--relative",
                "--name-only",
                BASE,
                commit,
                "--",
                ".",
            ],
            text=True,
            cwd=ev.HERE.parent,
        ).splitlines()
        allowed = {
            "tests/test_concurrent_mtp.py",
            "tests/test_prefill_chunk.py",
            "torch-ext/gb10_qwen4_lowbit/prefill_chunk.py",
            "torch-ext/gb10_qwen4_lowbit/prefill_group.py",
            "torch-ext/gb10_qwen4_lowbit/concurrent_mtp.py",
            "torch-ext/gb10_qwen4_lowbit/prefill_join.py",
            "dgpp_http_run.py",
            "dgpp_prompt_run.py",
            "dgpp_prompt_check.py",
            "test_dgpp_prompt.py",
        }
        check(
            set(names)
            == {ev.HERE.name + "/" + f for f in allowed}
            | {"gb10-qwen4-attention/torch-ext/gb10_qwen4_attention/short_prefill.py"},
            "Unrelated kernel changes",
        )


def check_plans(d, profile):
    means = {}
    outcomes = {}
    for name in plans(profile):
        means[name] = []
    for row, (name, idx) in zip(
        d["plans"], ((n, i) for n in plans(profile) for i in (0, 1)), strict=True
    ):
        ns = row["ns"]
        check(
            row["name"] == name
            and type(row["order"]) is int
            and row["order"] == idx
            and row["calls"] == jobs(profile, name)
            and all(type(x) is int for x in row["calls"].values())
            and len(ns) == REPEATS
            and all(client.positive(x) for x in ns),
            "Unexpected prefill",
        )
        means[name].extend(x / 1e6 for x in ns)
    for k, v in means.items():
        outcomes[k] = {
            "median_ms": statistics.median(v),
            "fastest_ms": min(v),
            "slowest_ms": max(v),
        }
    return outcomes


def delays(rows):
    clients = [c for row in rows for c in row["clients"]]
    first = [c["chunks"][0] / 1e6 for c in clients]
    second = [(c["chunks"][1] - c["chunks"][0]) / 1e6 for c in clients]
    return {
        "front_first_ms": statistics.median(
            first[i] for i in range(len(clients)) if i % 8 < 4
        ),
        "back_first_ms": statistics.median(
            first[i] for i in range(len(clients)) if i % 8 >= 4
        ),
        "front_gap_ms": statistics.median(
            second[i] for i in range(len(clients)) if i % 8 < 4
        ),
        "first_gap_p95_ms": client.rank(second, 0.95),
        "second_ms": statistics.median(
            a + b for a, b in zip(first, second, strict=True)
        ),
        "last_first_ms": statistics.median(
            max(c["chunks"][0] / 1e6 for c in r["clients"]) for r in rows
        ),
    }


def stream_metrics(rows, old):
    groups = {name: [] for name in HTTP}
    for i, (r, (name, idx)) in enumerate(zip(rows, WARM + ORDER, strict=True)):
        check(r["name"] == name, "Wrong HTTP order")
        http.response(r["sample"], idx, old)
        if i >= len(WARM):
            groups[name].append(r["sample"])
    out = {}
    for name, group in groups.items():
        row = http.summarize(group) | delays(group)
        paired = [
            a["wall"] / b["wall"] for a, b in zip(groups["base"], group, strict=True)
        ]
        row.update(
            paired=paired,
            wins=sum(v > 1 for v in paired),
            speed=row["tok_s"] / out["base"]["tok_s"] if name != "base" else 1.0,
        )
        out[name] = row
    return out


def audit(d, old, git):
    provenance(d, old, git)
    check(
        d["checked"]
        == [
            [name, idx, ev.fingerprint(old["runs"][idx])]
            for name in HTTP
            for idx in (0, 1)
        ],
        "Different tokens, cache, scores or commits",
    )
    return {
        "profile": d["profile"],
        "parent": d["parent"],
        "record": d["verified"],
        "prompt": check_plans(d, d["profile"]),
        "http": stream_metrics(d["requests"], old),
        "verified_tokens": len(d["checked"]) * 8 * http.N,
        "http_tokens": len(ORDER) * 8 * http.N,
        "peak": d["peak"],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", nargs="?", type=Path, default=OUT)
    p.add_argument("--inputs", type=Path, default=ev.OUT.parent)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    results = {}
    for k in http.PROFILES:
        row = ev.read(a.folder / (k + ".json"))
        results[k] = audit(row, reference(a.inputs, k, a.git), a.git)
    path = a.folder / "summary.json"
    if a.write:
        with path.open("x") as f:
            json.dump(results, f, indent=2, allow_nan=False)
            f.write("\n")
    check(results == ev.read(path), "Different prompt timing report")
    print(
        {
            k: {n: round(r["tok_s"], 2) for n, r in v["http"].items()}
            for k, v in results.items()
        }
    )
