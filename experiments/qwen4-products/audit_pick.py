"""Reconcile CUDA Rust Argmax evidence with the frozen full-model edit traces."""

import argparse
import csv
import io
import itertools
import json
import math
import re
import statistics
import subprocess
from pathlib import Path

import audit_edits
import edit_plan as edit
import pick_plan as plan
import tasks

STUDY = "be367551fa22b483073e73083a0ab56d9454b607"
DEST = edit.DATA / "product-choices"
check = plan.check


def check_sample(s, block, arm):
    check(
        s["block"] == block
        and s["arm"] == arm
        and type(s["wall_ns"]) is int
        and s["wall_ns"] > 0
        and type(s["graph_ms"]) is float
        and math.isfinite(s["graph_ms"])
        and s["graph_ms"] > 0,
        "Invalid graph or call time",
    )


def micro(data):
    check(
        data["build"] == "_gb10_qwen4_lowbit_cuda_" + plan.ENGINE[:7]
        and data["device"] == "NVIDIA GB10"
        and data["seed"] == 8452
        and data["source"] == {"commit": plan.ENGINE, "dirty": False},
        "Wrong selector build",
    )
    widths = [*range(1, 9), 16, 32, 64, 128, 256, 512, 1024]
    order = [
        (j, m)
        for j, triplet in enumerate(itertools.permutations(plan.MODES))
        for m in triplet
    ]
    out = []
    for w, r in zip(widths, data["trials"], strict=True):
        n = max(3, min(256, 2048 // w))
        check(
            r["repeat"] == n
            and r["rows"] == w
            and r["lookups"] == 3 + 6 * n
            and r["fp32_copy_bytes"] == 4 * 248320 * w
            and r["tile_and_id_bytes"] == w * (970 * 4 + 8)
            and r["prepare_ns"] > 0
            and re.fullmatch("[0-9a-f]{64}", r["output_sha256"]),
            "Wrong width, launch count, output or scratch",
        )
        for (b, m), s in zip(order, r["samples"], strict=True):
            check_sample(s, b, m)
        row = {"rows": w}
        for metric, factor, prefix in (
            ("graph_ms", 1000, "graph_us"),
            ("wall_ns", 0.001, "wall_us"),
        ):
            row[prefix] = {
                m: statistics.median(
                    s[metric] * factor / n for s in r["samples"] if s["arm"] == m
                )
                for m in plan.MODES
            }
        out.append(row)
    return out


def verify_order(rows, proof):
    check([(x["index"], x["mode"]) for x in rows] == plan.order(proof), "Out of order")


def validate(row, i, m, trace, gold, proof):
    check(
        row["index"] == i and row["mode"] == m and row["trace"] == edit.digest(trace),
        "Different input, selector or draft history",
    )
    plan.check_count(m, trace, row["calls"])
    if proof:
        check(
            "total_ns" not in row
            and row["proof"] == gold
            and type(row["audit_ns"]) is int
            and row["audit_ns"] > 0,
            "Full vocabulary mismatch",
        )
    else:
        check(
            "proof" not in row
            and "audit_ns" not in row
            and row["output"] == gold["output"]
            and row["cache"] == edit.digest(gold["cache"]),
            "Different timed output or final cache",
        )
        plan.check_window(row)


def evidence(data, profile, old, source, updates, versions):
    samples, weights = edit.fixtures(profile, source, updates)
    plan.evidence(old, profile, samples, weights)
    trace = {x["index"]: x["history"] for x in old["proofs"] if x["rule"] == "code"}
    check(
        data["commit"] == STUDY
        and data["engine"] == plan.ENGINE
        and data["finished"] is True
        and data["prepare_ns"] > 0
        and data["peak"] > 0
        and data["flags"] == [*edit.FLAGS[profile], "--rust-choice"]
        and data["sources"]
        == {f: tasks.digest((plan.HERE / f).read_bytes()) for f in plan.STUDY},
        "Wrong choice run",
    )
    keys = (
        "model",
        "revision",
        "seed",
        "os",
        "arch",
        "python",
        "gpu",
        "sm",
        "driver",
        "torch",
        "torch_git",
        "cuda",
        "triton",
        "kernels",
        "transformers",
        "nvidia-cublas",
        "safetensors",
        "pyarrow",
        "arm",
        "inputs",
        "cache_sha256",
        "limit",
        "warm_input",
        "warm_tokens",
    )
    check(
        all(data[k] == old[k] for k in keys)
        and all(data[k] == versions[k] for k in ("torch", "cuda"))
        and data["gpu"] == "NVIDIA GB10"
        and data["revision"] == tasks.REV,
        "Environment or inputs changed",
    )
    check(
        len(data["build"]) == 4
        and set(old["build"]) == set(data["build"])
        and all(
            v["kernel"] == {"commit": plan.ENGINE, "dirty": False}
            and v["kernel-builder"] == old["build"][k]["kernel-builder"]
            for k, v in data["build"].items()
        ),
        "Build mismatch",
    )
    matrices = data["matrices"]
    check(
        matrices == sorted(matrices)
        and sorted(set(matrices)) == old["widths"]
        and data["scratch_with_ids"] == sum(matrices) * (4 * 970 + 8),
        "Missing graph outputs",
    )
    rows = []
    for label, proof in (("timed", False), ("proofs", True)):
        verify_order(data[label], proof)
        for step, ((i, m), row) in enumerate(
            zip(plan.order(proof), data[label], strict=True)
        ):
            x = samples[i]
            validate(row, i, m, trace[i], x["gold"], proof)
            if proof:
                continue
            rows.append(
                {
                    "profile": profile,
                    "round": 1 + int(step >= 36),
                    "step": step + 1,
                    "case": x["case"],
                    "phase": x["kind"],
                    "index": i,
                    "mode": m,
                    "input_tokens": len(x["prompt"]),
                    "tokens": len(x["ids"]),
                    "blocks": len(trace[i]),
                    "verified_rows": sum(u[1] + 1 for u in trace[i]),
                    **{
                        k: row[k]
                        for k in (
                            "calls",
                            "first_ns",
                            "last_ns",
                            "total_ns",
                            "outer_ns",
                            "raw_ns",
                        )
                    },
                }
            )
    return samples, rows


def totals(rows):
    def stats(m):
        selected = [r for r in rows if r["mode"] == m]
        check(len(selected) == 24, "Wrong sample count")
        out = {
            k: sum(x[k] for x in selected)
            for k in (
                "tokens",
                "calls",
                "first_ns",
                "total_ns",
                "verified_rows",
                "blocks",
            )
        }
        out["rounds_ns"] = [
            sum(x["total_ns"] for x in selected if x["round"] == i) for i in (1, 2)
        ]
        out["decode_ns"] = out["total_ns"] - out["first_ns"]
        return out

    paired = {(r["round"], r["index"], r["mode"]): r["total_ns"] for r in rows}
    out = {m: stats(m) for m in plan.MODES}
    for m in plan.MODES[:-1]:
        out[m]["rust_faster"] = sum(
            paired[j, i, "rust"] < paired[j, i, m] for j in (1, 2) for i in range(12)
        )
        out[m]["rust_faster_both"] = sum(
            all(paired[j, i, "rust"] < paired[j, i, m] for j in (1, 2))
            for i in range(12)
        )
    return out


def verify_sources(git):
    if git:
        subprocess.run(
            ["git", "merge-base", "--is-ancestor", plan.ENGINE, STUDY],
            cwd=plan.ROOT,
            check=True,
        )
        for name in plan.STUDY:
            path = "experiments/qwen4-products/" + name
            check(
                subprocess.check_output(
                    ["git", "show", STUDY + ":" + path], cwd=plan.ROOT
                )
                == (plan.HERE / name).read_bytes(),
                "Study changed",
            )
        low = "kernels/gb10-qwen4-lowbit/"
        for name in (
            "src/choice.rs",
            "choice_cost.py",
            "tests/test_choice.py",
            "torch-ext/gb10_qwen4_lowbit/choice.py",
        ):
            path = low + name
            check(
                subprocess.check_output(
                    ["git", "show", plan.ENGINE + ":" + path], cwd=plan.ROOT
                )
                == (plan.ROOT / path).read_bytes(),
                "Selector changed",
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=DEST)
    p.add_argument("--source", type=Path, default=edit.DATA / "products")
    p.add_argument("--updates", type=Path, default=edit.DATA / "product-updates")
    p.add_argument("--edits", type=Path, default=edit.DATA / "code-edits")
    p.add_argument("--write", action="store_true")
    p.add_argument("--git", action="store_true")
    a = p.parse_args()
    verify_sources(a.git)
    versions = edit.read(a.folder / "micro.json")
    result = {"micro": micro(versions), "profiles": {}}
    records = []
    for k in edit.PROFILES:
        data = edit.read(a.folder / (k + ".json"))
        old = edit.read(a.edits / (k + ".json"))
        samples, rows = evidence(data, k, old, a.source, a.updates, versions)
        result["profiles"][k] = {
            "scratch_with_ids": data["scratch_with_ids"],
            "positions": sum(len(x["ids"]) for x in samples),
            "cache_values": sum(
                g["elements"] for x in samples for g in x["gold"]["cache"].values()
            ),
            "comparisons": totals(rows),
        }
        records.extend(rows)
    buf = io.StringIO()
    w = csv.DictWriter(buf, list(records[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(records)
    for file, text in (
        ("summary.json", json.dumps(result, indent=2, allow_nan=False) + "\n"),
        ("requests.csv", buf.getvalue()),
        ("pairs.csv", audit_edits.paired_times(a.folder, a.source, a.updates, "mode")),
    ):
        path = a.folder / file
        if a.write:
            path.write_text(text)
        check(path.read_bytes() == text.encode(), "Derived result changed")
    print(
        "15 widths, 216 timed generations, 108 independent proofs, matched inputs and histories"
    )


if __name__ == "__main__":
    main()
