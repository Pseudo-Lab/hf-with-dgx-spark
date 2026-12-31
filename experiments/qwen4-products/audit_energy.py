"""Validate independent NVML intervals against the exact delivered response and engine."""

import argparse
import csv
import io
import json
import subprocess
from pathlib import Path

import energy_meter
import energy_plan as plan

check = plan.check
REV = "42581cc4ab00ca12887c831dff4f12ab12bb6735"
FOLDER = plan.DATA / "product-energy"


def follow(window, last):
    start, _, mj = window["pre"][0]
    check(start > last[0], "Overlapping generation intervals")
    check(mj >= last[1], "Decreasing energy counter across requests")
    _, end, value = window["post"][-1]
    return end, value


def request(p, item, orig, index, round_id):
    raw = orig["data"]
    role = p.removeprefix("edit-")
    keys = ("input_ids", "output_ids", "cache")
    check(
        item["source"] == orig["source"]
        and item["diff"] == []
        and item["tokens"] == len(raw["output_ids"])
        and [item[k] for k in ("input", "output", "cache")]
        == [plan.digest(raw[k]) for k in keys]
        and item["response"] == raw["response"]
        and item["trace"] == orig["traces"].get(item["rule"]),
        "Changed generation, trace or state",
    )
    b = energy_meter.bounds(item["window"])
    t = item["timing"]
    check(
        type(t["total_ns"]) is int and 0 < t["total_ns"] <= b["outer_ns"],
        "Invalid engine duration",
    )
    if role in ("sparkles", "hibana"):
        check(
            raw["cache"] is None
            and t["output_tokens"] == item["tokens"]
            and t["prompt_tokens"] == len(raw["input_ids"])
            and t["ids_sha256"] == plan.sha(json.dumps(raw["input_ids"]).encode())
            and t["output_sha256"] == plan.sha(json.dumps(raw["output_ids"]).encode()),
            "Different peer output",
        )
    else:
        check(
            raw["cache"] and 0 < t["first_ns"] <= t["last_ns"] <= t["total_ns"],
            "Inconsistent engine output",
        )
    a, z = item["temperature"]
    check(all(type(x) is int and 0 <= x <= 120 for x in (a, z)), "Temperature")
    return {
        "process": p,
        "position": index,
        "round": round_id,
        "case": item["case"],
        "rule": item["rule"],
        "input_tokens": len(raw["input_ids"]),
        "tokens": item["tokens"],
        "engine_ns": t["total_ns"],
        **b,
        "start_c": a,
        "end_c": z,
        "response": item["response"],
    }


def total(rows):
    rounds = (1, 2)
    check(
        len(rows) == 6
        and all(
            sorted(x["case"] for x in rows if x["round"] == i) == sorted(plan.APPS)
            for i in rounds
        ),
        "Incomplete app set",
    )
    add = ("engine_ns", "outer_ns", "bracket_ns", "tokens", "mj", "next_mj")
    totals = {k: sum(x[k] for x in rows) for k in add}
    totals.update(
        round_mj=[sum(x["mj"] for x in rows if x["round"] == i) for i in rounds],
        round_mj_next=[
            sum(x["next_mj"] for x in rows if x["round"] == i) for i in rounds
        ],
        average_w=round(totals["mj"] * 1e6 / totals["bracket_ns"], 4),
        joules_per_k=round(totals["mj"] / totals["tokens"], 4),
        temp_c=[
            min(min(x["start_c"], x["end_c"]) for x in rows),
            max(max(x["start_c"], x["end_c"]) for x in rows),
        ],
    )
    return totals


def check_sources(git):
    expected = {}
    for file in plan.STUDY:
        raw = (plan.HERE / file).read_bytes()
        if git:
            ref = "experiments/qwen4-products/" + file
            check(
                raw
                == subprocess.check_output(
                    ["git", "show", REV + ":" + ref], cwd=plan.ROOT
                ),
                "Study source changed",
            )
        expected[file] = plan.sha(raw)
    return expected


def validate(root, updates, edits, git):
    study = check_sources(git)
    files = plan.read(updates / "summary.json")
    policies = plan.read(edits / "summary.json")
    records = {}
    ledger = []
    shared = {}
    for p in plan.PROCESSES:
        arm = p.removeprefix("edit-")
        want, sources = plan.cases(p, updates, edits)
        check(
            files["runs"][arm] == plan.sha((updates / arm / "run.json").read_bytes()),
            "Changed prior fixes",
        )
        if p not in plan.BASELINE:
            check(
                policies[arm]["file"]
                == plan.sha((edits / (arm + ".json")).read_bytes()),
                "Changed policy proof",
            )
        path = root / (p + ".json")
        raw = plan.read(path)
        check(
            raw["sources"] == study
            and raw["revision"] == REV
            and raw["process"] == p
            and raw["engine"] == want
            and raw["finished"] is True,
            "Engine or measurement changed",
        )
        seq = plan.order(p)
        trials = raw["trials"]
        check([(x["case"], x["rule"]) for x in trials] == seq, "Wrong request order")
        last = (-1, 0)
        rows = []
        for i, trial in enumerate(trials):
            sample = sources[trial["case"]]
            d = sample["data"]
            case = trial["case"]
            check(
                shared.setdefault(case, d["input_ids"]) == d["input_ids"],
                "Different task",
            )
            q = files["arms"][arm]["cases"][case]
            check(
                q["response"] == d["response"] and q["tokens"] == len(d["output_ids"]),
                "Unrelated score",
            )
            row = request(p, trial, sample, i + 1, 1 + int(i >= len(seq) // 2))
            rows.append(row)
            last = follow(trial["window"], last)
        groups = {
            rule: total([x for x in rows if x["rule"] == rule])
            for rule in dict.fromkeys(x["rule"] for x in rows)
        }
        grade = files["arms"][arm]["totals"]
        records[p] = {
            "sha256": plan.sha(path.read_bytes()),
            "rules": groups,
            "complete": grade["releases"],
            "extended": grade["full"],
            "checks": grade["main"],
        }
        ledger.extend(rows)
    check(len(ledger) == 90, "Missing measurements")
    for case in plan.APPS:
        check(
            len(
                {
                    x["response"]
                    for x in ledger
                    if x["case"] == case
                    and x["process"] in ("native", "bf16", "edit-bf16")
                }
            )
            == 1,
            "Original and KREW BF16 differ",
        )
    return records, ledger


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", nargs="?", type=Path, default=FOLDER)
    p.add_argument("--updates", type=Path, default=plan.DATA / "product-updates")
    p.add_argument("--edits", type=Path, default=plan.DATA / "code-edits")
    p.add_argument("--write", action="store_true")
    p.add_argument("--git", action="store_true")
    a = p.parse_args()
    data, rows = validate(a.folder, a.updates, a.edits, a.git)
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    outputs = {
        "summary.json": json.dumps(data, allow_nan=False, indent=2) + "\n",
        "requests.csv": buf.getvalue(),
    }
    for key, expected in outputs.items():
        path = a.folder / key
        if a.write:
            path.write_bytes(expected.encode())
        check(path.read_bytes() == expected.encode(), "Stale energy result " + key)
    for name, item in data.items():
        for k, group in item["rules"].items():
            print(
                name,
                k,
                "rounds (GPU mJ)",
                group["round_mj"],
                "per k tokens",
                group["joules_per_k"],
                "J",
            )
    print(len(rows), "responses matched")


if __name__ == "__main__":
    main()
