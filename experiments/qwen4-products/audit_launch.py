"""Rebuild first-file, full-session and exit clocks for the three GB10 graph limits."""

import argparse
import csv
import io
import json
import subprocess
from pathlib import Path

import audit_edits as edits
import launch_plan as plan
from launch_plan import CHECK, edit, tasks

COMMIT = "5bb5494183220b6cf4ca5dd73e298d206a786fff"
DEST = edit.DATA / "product-launch"


def metadata(profile, width, chosen, weights, git):
    source = {k: (plan.HERE / k).read_bytes() for k in plan.STUDY}
    if git:
        for name, value in source.items():
            path = "experiments/qwen4-products/" + name
            CHECK(
                subprocess.check_output(
                    ["git", "show", COMMIT + ":" + path], cwd=plan.ROOT
                )
                == value,
                "Launch program has changed",
            )
    return {
        **plan.manifest(profile, width, chosen, weights),
        "commit": COMMIT,
        "sources": {k: tasks.digest(b) for k, b in source.items()},
    }


def same_info(d, meta):
    CHECK(
        edit.digest({k: d[k] for k in meta}) == edit.digest(meta),
        "Changed settings or input data",
    )


def verify_proof(d, meta, chosen, prior):
    same_info(d, meta)
    cap = meta["cap"]
    profile = meta["profile"]
    env = d["env"]
    CHECK(
        env["gpu"] == "NVIDIA GB10"
        and env["sm"] == [12, 1]
        and env["revision"] == tasks.REV
        and env["arch"] == "aarch64"
        and prior["arm"] == profile
        and prior["engine"] == plan.ENGINE
        and prior["finished"] is True
        and all(prior[k] == v for k, v in env.items() if k != "sources")
        and d["build"] == prior["build"]
        and len(d["build"]) == 4
        and all(
            v["kernel"] == {"commit": plan.ENGINE, "dirty": False}
            for v in d["build"].values()
        )
        and d["warm_tokens"] == 32
        and d["warm_input"] == prior["warm_input"]
        and type(d["scratch"]) is int
        and d["scratch"] > 0,
        "Different device, software, kernel build or warmup",
    )
    CHECK(
        d["widths"] == [n for n in sorted(set(prior["matrices"])) if n <= cap]
        and d["widths"][-1] == cap,
        "Wrong graph width",
    )
    proofs = d["proofs"]
    for i, (row, x) in enumerate(zip(proofs, chosen, strict=True)):
        CHECK(
            row["index"] == i and row["proof"] == x["gold"],
            "Original greedy output, logits or state changed",
        )
        edits.verify_history(x, row["history"], profile, "code", capacity=cap)
        if cap == 1024:
            known = [
                v for v in prior["proofs"] if v["index"] == i and v["mode"] == "rust"
            ]
            CHECK(
                len(known) == 1
                and known[0]["proof"] == x["gold"]
                and known[0]["trace"] == edit.digest(row["history"]),
                "Reference-wide history differs from the matched Rust verification",
            )
    return [row["history"] for row in proofs]


def parsed(body, expected):
    CHECK(
        tasks.digest(body) == expected
        and body.endswith(b"\n")
        and body.count(b"\n") == 3,
        "Damaged CLI output",
    )
    # Read only actual line feeds. A Unicode separator inside a JSON string
    # does not terminate a line on the child process's stdout pipe.
    rows = [json.loads(line) for line in body.split(b"\n")[:-1]]
    for row in rows:
        json.dumps(row, allow_nan=False)
    return rows


def execution(body, info, meta, chosen, proof, history, index):
    same_info(info, meta)
    profile = meta["profile"]
    cap = meta["cap"]
    CHECK(info["index"] == index and plan.CAPS[index] == cap, "Changed process order")
    rows = parsed(body, info["stdout"])
    times = plan.verify_times(info["stamps"], info["gnu"], rows)
    first = times[0][0]
    third = times[2][0]
    end = times[3][0]
    internal = []
    for q, r, h in zip(chosen, rows, history, strict=True):
        plan.verify_line(r, q, profile, cap)
        plan.verify_trace(r, h, cap)
        CHECK(r["choice_bytes"] == proof["scratch"], "Selector scratch size changed")
        internal.append(round(r["total_seconds"] * 1e9))
    CHECK(
        0 < first - internal[0] < third and sum(internal) < third, "Missing launch cost"
    )
    gnu = plan.gnu_ns(info["gnu"])
    return {
        "profile": profile,
        "order": index + 1,
        "cap": cap,
        "first_complete_ns": first,
        "second_complete_ns": times[1][0],
        "third_complete_ns": third,
        "exit_ns": end,
        "exit_monotonic_raw_ns": times[3][1],
        "exit_realtime_ns": times[3][2],
        "gnu_seconds": info["gnu"].split()[0],
        "exit_minus_gnu_ns": end - gnu,
        "before_first_complete_excluding_model_ns": first - internal[0],
        "generation_s_1": rows[0]["total_seconds"],
        "generation_s_2": rows[1]["total_seconds"],
        "generation_s_3": rows[2]["total_seconds"],
        "first_token_s_1": rows[0]["ttft_seconds"],
        "model_sum_ns": sum(internal),
        "other_ns": third - sum(internal),
        "post_output_ns": end - third,
        "choice_calls": sum(q["choice_calls"] for q in rows),
        "prompt_matches": sum(q["prompt_matches"] for q in rows),
        "scratch_bytes": proof["scratch"],
        "stdout_sha256": info["stdout"],
    }


def all_profiles(folder, source, updates, choices, git):
    result = {}
    rows = []
    previous = None
    for profile in plan.PROFILES:
        chosen, weights = plan.fixtures(profile, source, updates)
        prior = edit.read(choices / (profile + ".json"))
        refs = {}
        for n, cap in enumerate(plan.CAPS):
            path = folder / f"{profile}-{n}"
            info = edit.read(path.with_suffix(".json"))
            if previous:
                CHECK(
                    all(
                        b > a for a, b in zip(previous, info["stamps"][0], strict=True)
                    ),
                    "Processes overlap or changed order",
                )
            previous = info["stamps"][-1]
            if cap not in refs:
                meta = metadata(profile, cap, chosen, weights, git)
                proof = edit.read(folder / f"{profile}-proof-{cap}.json")
                history = verify_proof(proof, meta, chosen, prior)
                refs[cap] = (meta, proof, history)
            meta, proof, history = refs[cap]
            rows.append(
                execution(
                    path.with_suffix(".jsonl").read_bytes(),
                    info,
                    meta,
                    chosen,
                    proof,
                    history,
                    n,
                )
            )
        tokens = sum(len(q["ids"]) for q in chosen)
        result[profile] = {
            "unique_output_tokens": tokens,
            "logits_per_proof": tokens * 248320,
            "cache_per_proof": sum(
                v["elements"] for q in chosen for v in q["gold"]["cache"].values()
            ),
            "caps": {},
        }
        for cap, (_, proof, hist) in refs.items():
            group = [r for r in rows if r["profile"] == profile and r["cap"] == cap]
            CHECK(
                len(group) == 2 and group[0]["order"] + group[1]["order"] == 7,
                "Missing mirrored pair",
            )
            blocks = [r[1] + 1 for trace in hist for r in trace]
            result[profile]["caps"][str(cap)] = {
                "widths": proof["widths"],
                "histogram": {str(k): blocks.count(k) for k in proof["widths"]},
                "same_history_as_wide": [
                    a == b for a, b in zip(hist, refs[1024][2], strict=True)
                ],
                "sums": {
                    k: sum(r[k] for r in group)
                    for k in (
                        "first_complete_ns",
                        "second_complete_ns",
                        "third_complete_ns",
                        "exit_ns",
                        "model_sum_ns",
                        "other_ns",
                    )
                },
            }
    return result, rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=DEST)
    p.add_argument("--source", type=Path, default=edit.DATA / "products")
    p.add_argument("--updates", type=Path, default=edit.DATA / "product-updates")
    p.add_argument("--choices", type=Path, default=edit.DATA / "product-choices")
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    data, rows = all_profiles(a.folder, a.source, a.updates, a.choices, a.git)
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    for filename, text in (
        ("summary.json", json.dumps(data, indent=2, allow_nan=False) + "\n"),
        ("launches.csv", out.getvalue()),
    ):
        path = a.folder / filename
        if a.write:
            path.write_bytes(text.encode())
        CHECK(path.read_bytes() == text.encode(), "Stale process results")
    print(
        "12 CLI processes, 36 full responses, 18 separate full-logit checks and 12 GNU time records"
    )


if __name__ == "__main__":
    main()
