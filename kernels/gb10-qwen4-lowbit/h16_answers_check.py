"""Audit an H16 or W3 MTP7 run against every score of its classic model."""

import argparse
import csv
import io
import json
from pathlib import Path

import answer_time
import evidence as ev
import expert_check
import final_summary
import greedy_check
import h16_check as mma
import holdout
import retrieval_check
import rust_check as rust
import summarize

OUT = ev.OUT.parent / "h16-answers"
PROFILES = ("parity-h16", "polish-h16", mma.inv.BASE)
SOURCES = (
    mma.SOURCES
    | rust.SOURCES
    | {
        "h16_answers_run.py",
        "h16_answers_check.py",
        "final_summary.py",
        "greedy_check.py",
        "expert_check.py",
        "holdout.py",
        "verify_weights.py",
    }
)


def paired_control(folder, profile, records, base, git):
    ev.check(profile in PROFILES, "Unknown calibration-free profile")
    control = ev.read(folder / (profile + ".json"))
    labels = ev.read(folder / "answers450" / (profile + ".json"))
    ev.validate(control, ev.read(records / "reference.json"))
    summarize.sources(control, git)
    final_summary.audit(labels, base, control, git)
    ev.check(
        labels["profile"] == control["profile"] == profile
        and labels["engine"] == "classic"
        and labels["cache"] is True
        and control["build"] == labels["build"]
        and labels["protocol"] == base["protocol"],
        "Use the matching cyclic W3 greedy results",
    )
    return control, labels


def projections(data):
    method = "T" if data["profile"] == mma.inv.BASE else "D"
    ev.check(data["method"] == method, "Wrong expert or draft path")
    mma.conversion(data, False)


def audit(data, control, labels, *, git):
    retrieval_check.provenance(data, control, SOURCES, git, builds=mma.BUILDS)
    ev.check(
        len({b["kernel"]["commit"] for b in data["build"].values()}) == 1
        and data["profile"] == labels["profile"] == control["profile"]
        and data["profile"] in PROFILES
        and data["control"] == control["verified"]
        and data["cache"] == control["cache"]["sha256"]
        and data["traces"] == ev.fingerprint(control["traces"])
        and data["inputs"] == holdout.INPUT_SHA
        and data["baseline"] == labels["verified"]
        and data["storage"] == mma.layout(control, True),
        "Changed expert conversion, inputs or control",
    )
    ev.sha(data["cache"])
    ev.check(
        data["depth"] == 7
        and data["projection_bits"] == expert_check.PACK
        and data["packed_layers"] == 4
        and data["draft_bytes"] == expert_check.draft_bytes(expert_check.PACK)
        and data["prefill_bytes"] == greedy_check.RESIDENT
        and data["screen_head"] is False
        and data["peak"] >= data["prefill_bytes"] + data["draft_bytes"],
        "Wrong draft or prefill configuration",
    )
    projections(data)
    ev.check(
        len(data["decoded"]) == 80 and data["decoded"] == data["source_matrices"],
        "Incomplete post-run permutation check",
    )
    for sha in data["decoded"]:
        ev.sha(sha)
    return rust.detail(data, labels["results"], wide=True, screened=False)


def reference_times(base, records, panel, git):
    # Include the cost of every incorrect answer in the denominator.
    raw, _, native, _ = prior = rust.controls(records, panel / "holdout", git=git)
    ev.check(native == base, "Changed baseline")
    timers = ev.read(panel / "response" / "reference.json")
    answer_time.response.audit(timers, native, raw, git)
    accelerated = ev.read(panel / "attn-proj-evaluation" / "rust.json")
    rust.validate(
        accelerated,
        *prior,
        git=git,
        experts=True,
        wide=True,
        head_qkv=True,
        gate_kv=True,
        attn_proj=True,
    )
    return {
        "reference": (native["results"], timers["requests"]),
        "attn-proj": (native["results"], accelerated["timed"]),
    }


def compare(series):
    rows, pairs = [], {}
    original = series["reference"][0]
    for name, (labels, clocks) in series.items():
        ms = [r["total_ns"] / 1e6 for r in clocks]
        pairs[name] = labels, ms
        for task in answer_time.TASKS:
            fields = answer_time.measure(original, labels, ms, task, clocks)
            rows.append({"profile": name, "task": task, **fields})
    return rows, answer_time.gains(pairs)


def report(out, profile, folder, records, panel, *, git, write):
    base = ev.read(panel / "holdout" / "reference.json")
    control, labels = paired_control(folder, profile, records, base, git)
    data = ev.read(out / (profile + ".json"))
    detail = audit(data, control, labels, git=git)
    series = reference_times(base, records, panel, git)
    series[profile] = labels["results"], data["timed"]
    rows, detail["gains"] = compare(series)
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    for suffix, content in (
        (".csv", stream.getvalue()),
        ("-proof.json", json.dumps(detail, indent=2, allow_nan=False) + "\n"),
    ):
        path = out / (profile + suffix)
        if write:
            path.write_text(content)
        ev.check(path.read_bytes() == content.encode(), "Stale expert benchmark")
    return stream.getvalue()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("profile", choices=PROFILES)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--folder", type=Path)
    p.add_argument("--records", type=Path, default=ev.OUT)
    p.add_argument("--panel", type=Path, default=ev.OUT.parent)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    folder = a.folder or a.panel / (
        "h16-refit" if a.profile == "polish-h16" else "parity-model"
    )
    print(
        report(a.out, a.profile, folder, a.records, a.panel, git=a.git, write=a.write),
        end="",
    )
