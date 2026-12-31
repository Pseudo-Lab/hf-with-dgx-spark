"""Audit greedy-only Qwen 4 results against original and full-score controls on CPU."""

import argparse
import csv
import io
import json
import re
from pathlib import Path

import accelerated_summary as history
import community_summary as community
import evidence as ev
import quick_suite
import summarize
import trace_check

DEPTH = {"plain": 0, "mtp2": 2, "dfauto": 7, "mtauto": 5}
RESIDENT = (2_106_589_184 - ev.V * 2048) * 2
RUST = ev.HERE.parent / "gb10-binary-draft"
METHODS = (
    *DEPTH,
    *("screen-" + k for k in DEPTH),
    "resident-mtauto",
    "rust-mtauto",
    "screen-rust-mtauto",
    "resident-rust-mtauto",
)


def rust(name):
    return name.endswith("rust-mtauto")


def settings(name):
    ev.check(name in METHODS, "Unknown deployment")
    keep = name.startswith("resident-")
    mode = name.removeprefix("resident-").removeprefix("screen-").removeprefix("rust-")
    return mode, keep or name.startswith("screen-"), keep


PROFILE = "lossless-plus"
LOWBIT = ("compact-fast", "channel-3", "channel-4", "coupled-4")


def deployments(profile):
    ev.check(profile == PROFILE or profile in LOWBIT, "Unsupported verifier")
    return METHODS if profile == PROFILE else ("dfauto", "mtauto", "rust-mtauto")


DEST = ev.OUT.parent / "greedy"
SOURCES = {
    "greedy_run.py",
    "greedy_check.py",
    "accelerated.py",
    "accelerated_summary.py",
    "accuracy.py",
    "benchmark_model.py",
    "boundary.py",
    "community_summary.py",
    "evidence.py",
    "experiment.py",
    "limits_check.py",
    "public_local.py",
    "public_suite.py",
    "quality.py",
    "quick_suite.py",
    "record.py",
    "study.py",
    "summarize.py",
    "trace_check.py",
    "verify_weights.py",
}
INDEX_BYTES = ev.V * (2048 * 5 // 8 + 16 * 4 + 8)
DF_ID = "162f0a55c9d0649a91eaf7d4514df15f6c5c95c8"
DF_SHA = "50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d"


def controls(records, prior, *, git, profile=PROFILE):
    reference = ev.read(records / "reference.json")
    control = ev.read(records / (profile + ".json"))
    answers = ev.read(records / (profile + "-answers.json"))
    baseline = ev.read(prior / profile / "plain.json")
    ev.validate(reference, reference)
    ev.validate(control, reference)
    ev.continuations(answers, control, ev.read(records / (PROFILE + "-answers.json")))
    history.mode(baseline, control, answers, baseline, reference, git=git)
    return reference, control, answers, baseline


def boundary_record(entry):
    return {
        "input": entry["prompt_sha256"],
        "output": entry["output_sha256"],
        "state": ev.fingerprint(entry["state"]),
        "full": ev.fingerprint(entry),
    }


def coverage(rows, depth, screened, *, mtp_wide=False):
    ev.check(not mtp_wide or depth == 7, "Unexpected wide MTP depth")
    result = history.proposals(
        rows, depth, depth == 7 and not mtp_wide, mtp_auto=depth == 5 or mtp_wide
    )
    for row in rows:
        screened_rows = row["single_steps"] + sum(
            (k + 1) * n for k, _, n in row.get("checked", ())
        )
        used = row["projected"]
        ev.check(
            type(used) is int and used == (screened_rows if screened else 0),
            "Skipped or repeated output rows",
        )
    return result


def identity(data, control, natural, plain):
    traces = control["traces"]
    ev.check(
        data["baseline"] == plain["verified"]
        and data["traces_sha256"] == ev.fingerprint(traces)
        and data["greedy_traces"]
        == {k: ev.fingerprint([v["output"], v["cache"]]) for k, v in traces.items()}
        and data["weights_sha256"] == ev.fingerprint(control["weights"])
        and data["forced_sha256"] == ev.fingerprint(plain["forced"])
        and data["rejected"] == 13,
        "Weight, cache, replay or control changed",
    )
    ev.check(
        data["natural"]
        == {
            "kmmlu": [ev.fingerprint(row["output"]) for row in natural["answers"]],
            "json": [
                ev.fingerprint(row["output"]) for row in control["quality"]["checks"]
            ],
        },
        "Different greedy answers",
    )
    ev.check(
        data["limits"] == [boundary_record(row) for row in plain["cases"]],
        "Boundary score, token or cache mismatch",
    )
    for k, series in data["timing"]["cases"].items():
        for row in series["samples"]:
            ev.check(
                row["output_sha256"]
                == ev.fingerprint(traces[k]["output"][: row["output_tokens"]]),
                "Timed outputs changed",
            )


def environment(d, base, git):
    trace_check.environment(d, base)
    ev.check(
        d["verified"]
        == ev.fingerprint({k: v for k, v in d.items() if k != "verified"}),
        "Edited measurement",
    )
    ev.check(d["method"] in deployments(d["profile"]), "Unknown deployment")
    expected = {ev.HERE.name, summarize.RMS.name, summarize.ATTN.name}
    if rust(d["method"]):
        expected.add(RUST.name)
    ev.check(
        d["build"].keys() == expected,
        "Missing kernel",
    )
    for b in d["build"].values():
        for k in ("kernel", "kernel-builder"):
            ev.check(
                b[k]["dirty"] is False
                and re.fullmatch(r"[a-f0-9]{40}", b[k]["commit"]),
                "Invalid build",
            )
    ev.check(d["sources"].keys() == SOURCES, "Missing code fingerprints")
    commit = d["build"][ev.HERE.name]["kernel"]["commit"]
    for name, sha in d["sources"].items():
        ev.sha(sha)
        if git:
            p = summarize.SOURCES.get(name, ev.HERE) / name
            ev.check(sha == summarize.historical(commit, p), "Changed source " + name)


def audit(data, reference, control, natural, plain, *, git):
    environment(data, reference, git)
    ev.check(
        data["profile"] == control["profile"] == plain["profile"], "Wrong verifier"
    )
    name = data["method"]
    method, screen, resident = settings(name)
    depth = DEPTH[method]
    parallel = depth == 7
    search = ev.V * (2048 // 4 + 2 * 2048 // 256)
    if rust(name):
        search = ev.V * (2048 // 8 + 4 * 2048 // 256)
    draft = 0 if depth == 0 else search + (790317568 if parallel else 1717249536)
    ev.check(
        data["depth"] == depth
        and data["index_bytes"] == (INDEX_BYTES if screen else 0)
        and data["prefill_bytes"] == (RESIDENT if resident else 0)
        and data["draft_bytes"] == draft
        and data["model_bytes"] == control["model_bytes"] <= data["load_peak"]
        and data["draft_revision"] == (DF_ID if parallel else None)
        and data["draft_sha256"] == (DF_SHA if parallel else None),
        "Invalid memory or draft",
    )
    ev.check(
        all(
            ev.finite(data[k]) and data[k] > 0
            for k in ("load_s", "prepare_s", "capture_s")
        )
        and data["draft_s"] >= 0,
        "Invalid setup cost",
    )
    identity(data, control, natural, plain)
    times = ev.timing(data["timing"])
    for k, series in data["timing"]["cases"].items():
        for n in (32, 128):
            samples = [s for s in series["samples"] if s["output_tokens"] == n]
            times[k][str(n)]["coverage"] = coverage(samples, depth, screen)

    def proposals(rows, level):
        return history.proposals(rows, level, parallel, mtp_auto=level == 5)

    public = community.public(data["public"])
    public["coverage"] = proposals(data["public"]["samples"], depth)
    history.compare_public(data["public"], plain["public"], True)
    quick = quick_suite.check(data["quick"], plain["quick"], depth, proposals)
    return {
        "index_bytes": data["index_bytes"],
        "prefill_bytes": data["prefill_bytes"],
        "draft_bytes": draft,
        "peak_bytes": data["timing"]["peak"],
        "fixed": times,
        "public": public,
        "quick": quick,
    }


def collect(folder, records, prior, git, complete, profile=PROFILE):
    args = controls(records, prior, git=git, profile=profile)
    rows = {}
    measurements = {}
    for method in deployments(profile):
        path = folder / (method + ".json")
        if not path.exists() and not complete:
            continue
        d = ev.read(path)
        ev.check(d["method"] == method, "Mislabelled method")
        rows[method] = audit(d, *args, git=git)
        measurements[method] = d
    ev.check(len(rows) > 0, "No measurements")
    hashes = {}
    for name, d in measurements.items():
        for key, version in d["build"].items():
            ev.check(hashes.setdefault(key, version) == version, "Different builds")
        mode, screen, resident = settings(name)
        if profile in LOWBIT and rust(name):
            rows[name]["paired_with"] = mode
            rows[name]["paired"] = history.compare_public(
                d["public"], measurements[mode]["public"], True
            )
        if screen:
            prior_method = (
                ("screen-" if resident else "") + ("rust-" if rust(name) else "") + mode
            )
            rows[name]["paired_with"] = prior_method
            base = measurements[prior_method]
            stats = history.compare_public(d["public"], base["public"], True)
            for a, b in zip(
                d["public"]["samples"], base["public"]["samples"], strict=True
            ):
                ev.check(
                    all(
                        a.get(k) == b.get(k)
                        for k in ("matched", "checked", "single_steps", "drafted")
                    ),
                    "Different proposals",
                )
            rows[name]["paired"] = stats
    return rows


def table(rows):
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(
        (
            "method",
            "paired_with",
            "prefill_bytes",
            "payload_index_bytes",
            "peak_bytes",
            "short_tok_s",
            "code_tok_s",
            "public_median",
            "public_wall_tok_s",
            "paired_decode",
            "paired_wall",
            "wins_wall",
        )
    )
    for mode, d in rows.items():
        pair = d.get("paired", {})
        writer.writerow(
            [
                mode,
                d.get("paired_with"),
                d["prefill_bytes"],
                d["index_bytes"],
                d["peak_bytes"],
                *(d["fixed"][k]["128"]["decode_tok_s"]["median"] for k in ev.CASES),
                d["public"]["decode_tok_s"]["median"],
                d["public"]["e2e_tok_s"],
                pair.get("decode_tok_s", {}).get("median"),
                pair.get("e2e_tok_s", {}).get("median"),
                pair.get("e2e_tok_s", {}).get("wins"),
            ]
        )
    return buf.getvalue()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=DEST)
    parser.add_argument("--records", type=Path, default=ev.OUT)
    parser.add_argument("--prior", type=Path, default=history.OUT)
    parser.add_argument("--profile", choices=(PROFILE, *LOWBIT), default=PROFILE)
    for flag in ("git", "complete", "write"):
        parser.add_argument("--" + flag, action="store_true")
    a = parser.parse_args()
    rows = collect(a.folder, a.records, a.prior, a.git, a.complete, a.profile)
    files = {
        "summary.csv": table(rows),
        "summary.json": json.dumps(rows, allow_nan=False, indent=2) + "\n",
    }
    for name, v in files.items():
        p = a.folder / name
        if a.write:
            p.write_text(v)
        ev.check(p.read_text() == v, "Stale comparison")
    print(files["summary.csv"], end="")
