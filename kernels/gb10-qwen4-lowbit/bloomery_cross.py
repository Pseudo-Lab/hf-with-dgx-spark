"""Separate Bloomery's last-input arithmetic and DFlash2 through EOS or the task cap.

All four natural-length runs use one diagnostic build. Keep generated IDs
private. Export grades, per-request times and first divergence positions.
"""

import argparse
import json
import re
import subprocess
from pathlib import Path
from types import SimpleNamespace

import bloomery_check as bc
import bloomery_close as first
import bloomery_run as driver
import evidence as ev
import external_eval as external
import external_summary
import holdout
import qwengine_splits as split
import retrieval_check
import sparkles_check as tables
import summarize
import trace_check

ORDER = ("base-batch", "df-batch", "df-step", "base-step")
PAIRS = (
    ("base", "base-batch"),
    ("df", "df-step"),
    ("base-batch", "df-step"),
    ("base-batch", "base-step"),
    ("df-batch", "df-step"),
    ("base-batch", "df-batch"),
    ("base-step", "df-step"),
    ("base", "df-batch"),
    ("base-step", "df"),
)
SOURCES = first.SOURCES | {"bloomery_cross.py"}
TASKS = ("all", "kmmlu", "ko", "en")


def settings(case, isolated):
    mode, branch = case.split("-")
    return {
        **bc.settings(mode),
        "build": first.BUILD,
        "binary": isolated["binary"],
        "last_input": branch,
    }


def filter_rows(rows, tag):
    return [r for r in rows if tag == "all" or r["task"] == tag]


def audit_arm(doc, case, isolated, base, git):
    mode = case.split("-")[0]
    tables.seal(doc)
    trace_check.environment(doc, base)
    ev.check(
        doc["control"] == isolated["verified"]
        and doc["case"] == case
        and doc["sources"].keys() == SOURCES
        and doc["sources"][first.PATCH] == first.BUILD["diff"]
        and re.fullmatch("[0-9a-f]{40}", doc["commit"]),
        "Changed intervention or source",
    )
    for path, sha in doc["sources"].items():
        ev.sha(sha)
        if git:
            ev.check(
                summarize.historical(doc["commit"], retrieval_check.source(path))
                == sha,
                "Changed source " + path,
            )
    labels = doc["answers"]
    tables.seal(labels)
    ev.check(
        labels["engine"] == "last-" + case
        and labels["input_ids"] == holdout.INPUT_SHA
        and labels["setup"] == settings(case, isolated)
        and labels["workload"] == base["answers"]["workload"]
        and labels["drivers"] == base["answers"]["drivers"]
        and doc["closing_rows"] == isolated["proof"]["closing_rows"][24:],
        "Wrong scope, prompt split or executable",
    )
    for row, clock, old, ref in zip(
        labels["results"],
        doc["clocks"],
        base["answers"]["results"],
        base["clocks"],
        strict=True,
    ):
        external_summary.row_valid(row, old)
        bc.meter(clock, mode, row, holdout.LIMITS[row["task"]])
        ev.check(
            clock["prompt_tokens"] == ref["prompt_tokens"]
            and clock["output_sha256"] == row["output_sha256"]
            and clock["output_tokens"] == row["length"]
            and clock["eos"] == row["eos"]
            and clock["total_ns"] / 1e6 == row["total_ms"],
            "Inconsistent clocks and answers",
        )
    ev.check(
        (sum(x["drafted"] for x in doc["clocks"]) > 0) == (mode == "df"),
        "Changed speculative policy",
    )


def run_arm(a, isolated, case, base, root, model, draft, exe, _repo):
    import record

    dst = a.folder / (case + ".json")
    if dst.exists():
        audit_arm(ev.read(dst), case, isolated, base, True)
        return
    mode, branch = case.split("-")
    work = a.private / "cross" / case
    work.mkdir(parents=True, mode=0o700, exist_ok=True)
    path = work / "tokens.json"
    ev.check(
        not path.exists() and first.bloomery_draft.hash_file(exe) == isolated["binary"],
        "Use a fresh case and the same build",
    )
    job = SimpleNamespace(mode=mode, private=work, target=model, draft=draft, bin=exe)
    inputs = external.prepare(root)
    doc = record.environment([retrieval_check.source(p) for p in sorted(SOURCES)])
    doc.update(
        case=case,
        control=isolated["verified"],
        commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ev.ROOT, text=True
        ).strip(),
        clocks=[],
    )
    raw = {
        "engine": "last-" + case,
        "setup": settings(case, isolated),
        "drivers": external.source(),
        "workload": external.engines.digest(inputs),
        "samples": [],
    }
    with driver.session(job, last_id=branch) as (_, request):
        for j, x in enumerate(inputs, 1):
            sample, clock = request(x)
            raw["samples"].append(sample)
            doc["clocks"].append(clock)
            if j % 50 == 0:
                print(case, j, flush=True)
    doc["closing_rows"] = first.check_routes(
        (work / (mode + ".log")).read_bytes(),
        branch,
        [(x["ids_sha256"], len(x["ids"])) for x in inputs],
    )
    external.save(path, raw)
    doc["answers"] = external_summary.grade(root, path)
    doc["verified"] = ev.fingerprint(doc)
    record.save(work / "audit.json", doc)
    audit_arm(doc, case, isolated, base, True)
    record.save(dst, doc)
    print(case, bc.stats(doc["clocks"]), flush=True)


def read_private(private, docs, root=None):
    ids = {}
    for name in bc.MODES:
        ids[name] = split.raw(
            private / "bloomery", name, "holdout", docs[name]["clocks"]
        )
    for name in ORDER:
        folder = private / "cross" / name
        if root is not None:
            ev.check(
                external_summary.grade(root, folder / "tokens.json")
                == docs[name]["answers"],
                "Regrade failed",
            )
        ids[name] = split.raw(folder, "tokens", "holdout", docs[name]["clocks"])
    replay = {}
    for name in ORDER:
        short = ev.read(private / "last-id" / name / "rows.json")[24:]
        replay[name] = [
            row[0] == seq[0] for row, seq in zip(short, ids[name], strict=True)
        ]
    return {
        "runs": {k: d["verified"] for k, d in docs.items()},
        "first_matches": replay,
        "positions": {
            a + "_" + b: [
                split.split(x, y) for x, y in zip(ids[a], ids[b], strict=True)
            ]
            for a, b in PAIRS
        },
    }


def partition(left, right, offsets, groups, idx, jdx, ma, mb):
    records = []
    for a, b, p, g, x, y in zip(left, right, offsets, groups, ma, mb, strict=True):
        external_summary.row_valid(b, a)
        ev.check(
            type(p) is int
            and 0
            <= p
            <= min(a["length"], b["length"]) + int(a["length"] != b["length"])
            and ((p == 0) == (a["output_sha256"] == b["output_sha256"]))
            and type(x) is type(y) is bool
            and (not x or not y or (p == 1) == (g[idx] != g[jdx])),
            "Invalid first divergence",
        )
        records.append(
            {"task": a["task"], "p": p, "was": a["correct"], "ok": b["correct"]}
        )
    return records


def summarize_pairs(rows, tag):
    panel = filter_rows(rows, tag)
    return {
        "task": tag,
        "requests": len(panel),
        "same": sum(r["p"] == 0 for r in panel),
        "first": sum(r["p"] == 1 for r in panel),
        "later": sum(r["p"] > 1 for r in panel),
        "last_change": max(r["p"] for r in panel),
        "before": sum(r["was"] for r in panel),
        "after": sum(r["ok"] for r in panel),
        "gained": sum(not r["was"] and r["ok"] for r in panel),
        "lost": sum(r["was"] and not r["ok"] for r in panel),
        "gained_at_first": sum(not r["was"] and r["ok"] and r["p"] == 1 for r in panel),
        "lost_at_first": sum(r["was"] and not r["ok"] and r["p"] == 1 for r in panel),
    }


def tables_for(docs, isolated, proof):
    tables.seal(proof)
    ev.check(
        set(proof["first_matches"]) == set(ORDER)
        and proof["runs"] == {k: v["verified"] for k, v in docs.items()}
        and set(proof["positions"]) == {a + "_" + b for a, b in PAIRS},
        "Unpaired records",
    )
    same = {**{k: [True] * 450 for k in bc.MODES}, **proof["first_matches"]}
    out = []
    for a, b in PAIRS:
        rows = partition(
            docs[a]["answers"]["results"],
            docs[b]["answers"]["results"],
            proof["positions"][a + "_" + b],
            isolated["proof"]["groups"][24:],
            first.COLUMNS.index(a),
            first.COLUMNS.index(b),
            same[a],
            same[b],
        )
        for tag in TASKS:
            out.append({"baseline": a, "candidate": b, **summarize_pairs(rows, tag)})
    rates = []
    for case in ORDER:
        doc = docs[case]
        for tag in TASKS:
            selected = [
                (r, t, x)
                for r, t, x in zip(
                    doc["answers"]["results"], doc["clocks"], same[case], strict=True
                )
                if tag == "all" or r["task"] == tag
            ]
            clocks = [t for _, t, _ in selected]
            n = sum(r["correct"] for r, _, _ in selected)
            dt = sum(t["total_ns"] for t in clocks) / 1e9
            rates.append(
                {
                    "case": case,
                    "task": tag,
                    "correct": n,
                    "same_first_as_isolated": sum(x for _, _, x in selected),
                    "seconds": dt,
                    "correct_per_minute": n * 60 / dt,
                    **bc.stats(clocks),
                }
            )
    return out, rates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=bc.OUT / "cross")
    parser.add_argument("--panel", type=Path, default=bc.OUT.parent)
    parser.add_argument("--private", type=Path)
    parser.add_argument("--git", action="store_true")
    parser.add_argument("--write", action="store_true")
    parser.add_argument(
        "--run", nargs=5, type=Path, metavar=("CKPT", "TARGET", "DRAFT", "EXE", "REPO")
    )
    parser.add_argument("--regrade", type=Path)
    a = parser.parse_args()
    ref = first.controls(a.panel, a.git)
    isolated = ev.read(a.panel / "bloomery" / "last-id.json")
    first.audit(isolated, ref, a.git)
    docs = ref[0].copy()
    dst = a.folder / "positions.json"
    ev.check(
        not a.regrade or a.private is not None, "Regrade requires local token records"
    )
    if a.run:
        import record

        ev.check(
            a.git
            and a.write
            and a.private
            and not dst.exists()
            and not subprocess.check_output(
                ["git", "status", "--porcelain"], cwd=ev.ROOT
            ),
            "Use --git --write, a new output and a clean revision",
        )
        record.setup()
        first.build_files(a.run[-1])
        driver.weights(
            SimpleNamespace(mode="df", target=a.run[1], draft=a.run[2]),
            bc.settings("df"),
        )
        a.folder.mkdir(exist_ok=True, parents=True)
        for case in ORDER:
            run_arm(a, isolated, case, docs["base"], *a.run)
    for case in ORDER:
        docs[case] = ev.read(a.folder / (case + ".json"))
        audit_arm(docs[case], case, isolated, docs["base"], a.git)
    ev.check(
        len({docs[k]["commit"] for k in ORDER}) == 1,
        "Inconsistent release of diagnostic scripts",
    )
    if a.private:
        ev.check(
            isolated["proof"] == first.private_proof(a.private, ref[2], ref[3]),
            "Missing one-token proof",
        )
        values = read_private(a.private, docs, a.regrade)
        values["verified"] = ev.fingerprint(values)
        if a.run:
            dst.write_text(json.dumps(values, indent=2, allow_nan=False) + "\n")
        ev.check(ev.read(dst) == values, "Private token mismatch")
    for key, rows in zip(
        ("pairs", "rates"), tables_for(docs, isolated, ev.read(dst)), strict=True
    ):
        raw = tables.table(rows).encode()
        path = a.folder / (key + ".csv")
        if a.write:
            path.write_bytes(raw)
        ev.check(path.read_bytes() == raw, "Stale " + key)
    print("Audited four full diagnostic runs, 450 inputs each")


if __name__ == "__main__":
    main()
