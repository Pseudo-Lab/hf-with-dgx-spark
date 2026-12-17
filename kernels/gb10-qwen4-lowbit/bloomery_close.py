"""Cross the prompt's last-row arithmetic with draft loading, one output token per input."""

import argparse
import json
import re
import subprocess
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import bloomery_check as bc
import bloomery_draft
import bloomery_run as driver
import engines
import evidence as ev
import external_eval
import qwengine_splits as split
import retrieval_check
import sparkles_check
import summarize
import trace_check

# One instrumented binary. Keep the same target, draft and greedy settings as
# the release, except for n_predict=1 and the explicit last-row intervention.
CASES = ("base-batch", "base-step", "df-step", "df-batch")
COLUMNS = (*bc.MODES, *CASES)
PATCH = "bloomery-last-id.diff"
SOURCES = bc.SOURCES | {PATCH, "bloomery_close.py", "qwengine_splits.py"}
BUILD = {
    "upstream": bc.RELEASE["revision"],
    "source": "62ebab540f5537f15694daab8342a485789f9ea8eb054d614da2762ebcc2e0cc",
    "patched": "faf6c383a68839a97e389be91556af293e8b968abbdebb8c6ce9dc3827b4d3e2",
    "diff": "c6e076808b48ecb3f2a4ccc7d29db464591e322bd0261fa8427802812462cdd7",
    "lock": "cd914d22487472e026c68812e7d4f02ae3d0c8d28967517857172c17379e56dd",
    "oxide": "ab2b6738a729d97db1cde2efa569f8c4cc7f9256",
    "arch": "sm_121a",
}
RUST = "crates/gpu-gates/src/bin/shared/serve_seats/qwen38.rs"


def build_files(repo):
    patched = (repo / RUST).read_bytes()
    diff = (ev.HERE / PATCH).read_bytes()
    insert = b"".join(
        line[1:]
        for line in diff.splitlines(True)
        if line.startswith(b"+") and not line.startswith(b"+++")
    )
    ev.check(
        summarize.digest(diff) == BUILD["diff"]
        and patched.count(insert) == 1
        and summarize.digest(patched) == BUILD["patched"]
        and summarize.digest(patched.replace(insert, b"")) == BUILD["source"]
        and bloomery_draft.hash_file(repo / "Cargo.lock") == BUILD["lock"],
        "Unexpected diagnostic source",
    )


def pattern(values):
    """First-appearance labels scoped to one prompt, with no token IDs."""
    seen = {}
    return "".join(str(seen.setdefault(x, len(seen))) for x in values)


def proof(outputs):
    ev.check(set(outputs) == set(COLUMNS), "Missing comparison")
    columns = []
    for k in COLUMNS:
        ids = outputs[k]
        ev.check(all(type(i) is int and 0 <= i < ev.V for i in ids), "Bad first ID")
        columns.append(ids)
    return {
        "groups": [pattern(v) for v in zip(*columns, strict=True)],
        "hash": {k: ev.fingerprint(outputs[k]) for k in COLUMNS},
    }


def counts(groups, first):
    # Each label is local to one question. Never compare it to another row.
    for s, where in zip(groups, first, strict=True):
        ev.check(
            type(s) is str
            and len(s) == len(COLUMNS)
            and s == pattern(s)
            and type(where) is int
            and where >= 0
            and (s[0] != s[1]) == (where == 1),
            "Changed equality classes or release split",
        )
    return {
        "requests": len(groups),
        "release_diff": sum(s[0] != s[1] for s in groups),
        "base_batch_reproduced": sum(s[0] == s[2] for s in groups),
        "df_step_reproduced": sum(s[1] == s[4] for s in groups),
        "switch_base": sum(s[2] != s[3] for s in groups),
        "switch_df": sum(s[4] != s[5] for s in groups),
        "batch_diff": sum(s[2] != s[5] for s in groups),
        "step_diff": sum(s[3] != s[4] for s in groups),
        "crossed": sum(s == "010110" for s in groups),
        "unchanged": groups.count("000000"),
    }


def controls(panel, git):
    folder = panel / "bloomery"
    raw = {k: ev.read(folder / (k + ".json")) for k in bc.MODES}
    for k, d in raw.items():
        bc.audit(d, k, panel, git=git)
    prior = ev.read(folder / "splits.json")
    sparkles_check.seal(prior)
    ev.check(
        prior["runs"] == {k: d["verified"] for k, d in raw.items()}, "Wrong release"
    )
    records = {
        tag: {k: d[field] for k, d in raw.items()}
        for tag, field in (("public", "public"), ("holdout", "clocks"))
    }
    split.audit(records, prior["positions"])
    prompts, where, tags = [], [], []
    for tag, rows in records.items():
        where.extend(prior["positions"][tag]["base_df"])
        for x, y in zip(rows["base"], rows["df"], strict=True):
            ev.check(x["prompt_tokens"] == y["prompt_tokens"], "Wrong length")
            prompts.append((x["ids_sha256"], x["prompt_tokens"]))
    tags.extend(["public"] * len(raw["base"]["public"]))
    tags.extend(r["task"] for r in raw["base"]["answers"]["results"])
    ev.check(
        Counter(tags) == {"public": 24, "kmmlu": 250, "ko": 100, "en": 100},
        "Wrong tasks",
    )
    return raw, prior, records, prompts, where, tags


def check_routes(lines, branch, prompts):
    entries = re.findall(
        rb"^krew last_id close=(true|false) rows=(\d+)$", lines, re.MULTILINE
    )
    sizes = []
    for (value, n), (_, total) in zip(entries, prompts, strict=True):
        ev.check(
            (value == b"true") == (branch == "batch") and 0 < int(n) <= total,
            "Missing or unexpected prefill branch",
        )
        sizes.append(int(n))
    return sizes


def private_proof(private, records, prompts):
    out = {}
    for mode in bc.MODES:
        out[mode] = [
            ids[0]
            for k, rows in records.items()
            for ids in split.raw(private / "bloomery", mode, k, rows[mode])
        ]
    lengths = []
    for case in CASES:
        mode, branch = case.split("-")
        folder = private / "last-id" / case
        rows = ev.read(folder / "rows.json")
        ids = []
        for row, (sha, total) in zip(rows, prompts, strict=True):
            value, m = row
            bc.meter(m, mode, {"ids_sha256": sha}, 1)
            ev.check(
                m["output_sha256"] == engines.digest([value])
                and (value in engines.STOPS) == m["eos"]
                and total == m["prompt_tokens"]
                and m["drafted"] == m["accepted"] == 0,
                "Invalid isolated request",
            )
            ids.append(value)
        out[case] = ids
        lengths.append(
            check_routes((folder / (mode + ".log")).read_bytes(), branch, prompts)
        )
    ev.check(all(r == lengths[0] for r in lengths), "Prompt segmentation changed")
    return {**proof(out), "closing_rows": lengths[0]}


def launch(a, data, prompts):
    import record

    root, suite, target, draft, executable, repo = a.run
    ev.check(a.private is not None, "A new private output folder is required")
    build_files(repo)
    record.setup()
    ev.check(
        a.git
        and not subprocess.check_output(["git", "status", "--porcelain"], cwd=ev.ROOT),
        "Use --git and a clean tree",
    )
    doc = record.environment([retrieval_check.source(n) for n in sorted(SOURCES)])
    doc.update(
        commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ev.ROOT, text=True
        ).strip(),
        build=BUILD,
        binary=bloomery_draft.hash_file(executable),
        controls=data["verified"],
        cases=list(CASES),
        n_predict=1,
        inputs=ev.fingerprint(prompts),
    )
    inputs = [
        dict(x, n=1)
        for x in (
            engines.workload(root, suite)["public"]["samples"]
            + external_eval.prepare(root)
        )
    ]
    ev.check(
        [(x["ids_sha256"], len(x["ids"])) for x in inputs] == prompts, "Changed input"
    )
    private = a.private / "last-id"
    private.mkdir(mode=0o700)
    for case in CASES:
        mode, branch = case.split("-")
        folder = private / case
        folder.mkdir(mode=0o700)
        job = SimpleNamespace(
            mode=mode, private=folder, target=target, draft=draft, bin=executable
        )
        if case == CASES[0]:
            driver.weights(
                SimpleNamespace(mode="df", target=target, draft=draft),
                bc.settings("df"),
            )
        rows = []
        if bloomery_draft.hash_file(executable) != doc["binary"]:
            raise ValueError("Probe executable changed")
        with driver.session(job, last_id=branch) as (_, request):
            for j, x in enumerate(inputs, 1):
                sample, meter = request(x)
                rows.append([sample["output"][0], meter])
                if j % 100 == 0:
                    print(case, j, flush=True)
        check_routes((folder / (mode + ".log")).read_bytes(), branch, prompts)
        external_eval.save(folder / "rows.json", rows)
        print(case, len(rows), flush=True)
    return doc


def audit(doc, controls, git):
    raw, prior, _, prompts, where, tags = controls
    sparkles_check.seal(doc)
    trace_check.environment(doc, raw["base"])
    ev.sha(doc["binary"])
    ev.check(
        re.fullmatch("[0-9a-f]{40}", doc["commit"])
        and doc["binary"] != bc.RELEASE["serve_sha256"]
        and set(doc["sources"]) == SOURCES
        and doc["sources"][PATCH] == BUILD["diff"]
        and doc["build"] == BUILD
        and doc["controls"] == prior["verified"]
        and doc["inputs"] == ev.fingerprint(prompts)
        and doc["cases"] == list(CASES)
        and type(doc["n_predict"]) is int
        and doc["n_predict"] == 1,
        "Changed build or prompts",
    )
    for file, sha in doc["sources"].items():
        ev.sha(sha)
        if git:
            ev.check(
                summarize.historical(doc["commit"], retrieval_check.source(file))
                == sha,
                "Wrong source " + file,
            )
    confirm = doc["proof"]
    ev.check(
        set(confirm) == {"groups", "hash", "closing_rows"}
        and set(confirm["hash"]) == set(COLUMNS),
        "Unknown columns",
    )
    for (_, n), k in zip(prompts, confirm["closing_rows"], strict=True):
        ev.check(type(k) is int and 0 < k <= n, "Invalid last call size")
    groups = confirm["groups"]
    counts(groups, where)
    for j, arm in enumerate(COLUMNS):
        ev.sha(confirm["hash"][arm])
        for i, other in enumerate(COLUMNS[:j]):
            equal = all(g[i] == g[j] for g in groups)
            ev.check(
                (confirm["hash"][arm] == confirm["hash"][other]) == equal,
                "Inconsistent first token hash",
            )
    result = []
    for task in ("public", "holdout", "kmmlu", "ko", "en"):
        ix = [
            i
            for i, t in enumerate(tags)
            if (t != "public" if task == "holdout" else t == task)
        ]
        result.append(
            {"task": task, **counts([groups[i] for i in ix], [where[i] for i in ix])}
        )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=bc.OUT)
    p.add_argument("--panel", type=Path, default=ev.OUT.parent)
    p.add_argument("--private", type=Path)
    p.add_argument("--git", action="store_true")
    p.add_argument(
        "--run",
        nargs=6,
        type=Path,
        metavar=("CKPT", "SUITE", "TARGET", "DRAFT", "EXE", "REPO"),
    )
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    source = controls(a.panel, a.git)
    _, prior, records, prompts, _, _ = source
    path = a.folder / "last-id.json"
    dst = a.folder / "last-id.csv"
    if a.run:
        ev.check(
            a.write and not path.exists() and not dst.exists(),
            "Use --write and fresh output",
        )
        a.folder.mkdir(parents=True, exist_ok=True)
        doc = launch(a, prior, prompts)
        doc["proof"] = private_proof(a.private, records, prompts)
        doc["verified"] = ev.fingerprint(doc)
        audit(doc, source, True)
        path.write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
    doc = ev.read(path)
    if a.private:
        ev.check(
            private_proof(a.private, records, prompts) == doc["proof"],
            "Wrong raw records",
        )
    rows = audit(doc, source, a.git)
    expected = sparkles_check.table(rows).encode()
    if a.write:
        dst.write_bytes(expected)
    ev.check(dst.read_bytes() == expected, "Stale last-ID crossover")
    print("Verified the last prompt row under two draft and two prefill configurations")


if __name__ == "__main__":
    main()
