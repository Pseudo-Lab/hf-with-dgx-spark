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
import plans
import retrieval_check
import rust_check as rust
import signed_check
import summarize

OUT = ev.OUT.parent / "h16-answers"
PROFILES = ("parity-h16", "polish-h16", mma.inv.BASE, mma.FIT3)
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
    mixed = profile == mma.FIT3
    control = ev.read((records if mixed else folder) / (profile + ".json"))
    if mixed:
        opts, budget = plans.layout(mma.FIT3, records)
        ev.check(
            control["options"] == opts and control["storage"] == budget,
            "Changed ring-fit3 plan or cost table",
        )
        mma.widths(control)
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
        "Use the matching cyclic greedy results",
    )
    return control, labels


def projections(data, *, rust_w3=False, control=None, shared=False):
    if shared:
        ev.check(
            not rust_w3
            and data["profile"] == "parity-h16"
            and data["method"] == "S"
            and data["shared_matrices"] == 80
            and data["calls"] == ["ps_up", "ps_down"] * 320,
            "Expected shared H16 on eight graphs",
        )
        mma.conversion({**data, "method": "T", "calls": []}, False)
        return
    if data["profile"] == mma.FIT3:
        ev.check(
            not rust_w3
            and control
            and control["profile"] == mma.FIT3
            and data["method"] == "M"
            and data["rust_matrices"] == 80
            and data["calls"] == mma.cyclic_calls(control, True) * 8,
            "Unexpected mixed W2/W3 graph dispatch",
        )
        mma.conversion({**data, "method": "T", "calls": []}, False)
        return
    if rust_w3:
        calls = data["calls"]
        ev.check(
            data["method"] == "W"
            and data["profile"] == mma.inv.BASE
            and data["rust_matrices"] == 80
            and len(calls) == 640
            and calls == ["w3_up", "w3_down"] * (len(calls) // 2),
            "Expected only Rust W3 expert captures",
        )
        # Use the same timing and draft guards as the classic W3 run.
        mma.conversion({**data, "method": "T", "calls": []}, False)
        return
    method = "T" if data["profile"] == mma.inv.BASE else "D"
    ev.check(data["method"] == method, "Wrong expert or draft path")
    mma.conversion(data, False)


def audit(data, control, labels, *, git, rust_w3=False, shared=False, signed=False):
    ev.check(
        ("signed" in data) == signed
        and (
            not signed or (rust_w3 and not shared and data["profile"] == mma.inv.BASE)
        ),
        "Unexpected INT8 variant",
    )
    sources = SOURCES | (signed_check.SOURCES if signed else set())
    retrieval_check.provenance(data, control, sources, git, builds=mma.BUILDS)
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
    projections(data, rust_w3=rust_w3, control=control, shared=shared)
    ev.check(
        len(data["decoded"]) == 80 and data["decoded"] == data["source_matrices"],
        "Incomplete post-run permutation check",
    )
    for sha in data["decoded"]:
        ev.sha(sha)
    detail = rust.detail(data, labels["results"], wide=True, screened=False)
    if signed:
        detail["signed"] = signed_check.table(data["signed"], control)
    return detail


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


def compare_w3(before, after, labels, name="rust-w3"):
    ev.check(
        before["source_matrices"] == after["source_matrices"]
        and before["baseline"] == after["baseline"]
        and before["full"] == after["full"],
        "Changed W3 weights, proposals or scores",
    )
    pairs = {
        k: (labels, [s["total_ns"] / 1e6 for s in row["timed"]])
        for k, row in (("reference", before), (name, after))
    }
    return answer_time.gains(pairs)[1]


def report(
    out,
    profile,
    folder,
    records,
    panel,
    *,
    git,
    write,
    rust_w3=False,
    regrade=None,
    shared=False,
    signed=False,
):
    base = ev.read(panel / "holdout" / "reference.json")
    control, labels = paired_control(folder, profile, records, base, git)
    if regrade is not None:
        final_summary.regrade(*regrade, labels)
    data = ev.read(out / (profile + ".json"))
    detail = audit(
        data, control, labels, git=git, rust_w3=rust_w3, shared=shared, signed=signed
    )
    if profile == mma.FIT3:
        detail["versus_bf16"] = final_summary.audit(labels, base, control, git)
    series = reference_times(base, records, panel, git)
    if rust_w3:
        before = ev.read(panel / "h16-answers" / (profile + ".json"))
        audit(before, control, labels, git=git)
        detail["versus_triton_w3"] = compare_w3(
            before, data, labels["results"], "signed-w3" if signed else "rust-w3"
        )
        series[profile] = labels["results"], before["timed"]
    if shared:
        earlier = ev.read(panel / "h16-answers" / (profile + ".json"))
        audit(earlier, control, labels, git=git)
        ev.check(
            earlier["source_matrices"] == data["source_matrices"]
            and earlier["full"] == data["full"],
            "Changed H16 operands, draft history or logits",
        )
        series[profile] = labels["results"], earlier["timed"]
    tag = "h16-shared" if shared else "rust-w3" if rust_w3 else profile
    if signed:
        earlier = ev.read(panel / "w3-mma" / (profile + ".json"))
        audit(earlier, control, labels, git=git, rust_w3=True)
        detail["versus_rust_w3"] = compare_w3(
            earlier, data, labels["results"], "signed-w3"
        )
        series["rust-w3"] = labels["results"], earlier["timed"]
        tag = "signed-w3"
    series[tag] = labels["results"], data["timed"]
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
    p.add_argument("--out", type=Path)
    p.add_argument("--rust-w3", action="store_true")
    p.add_argument("--folder", type=Path)
    p.add_argument("--records", type=Path, default=ev.OUT)
    p.add_argument("--panel", type=Path, default=ev.OUT.parent)
    p.add_argument("--regrade", type=Path, nargs=2, metavar=("ROOT", "PRIVATE"))
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    p.add_argument("--shared", action="store_true")
    p.add_argument("--signed", action="store_true")
    a = p.parse_args()
    if a.signed:
        ev.check(
            a.rust_w3 and a.profile == mma.inv.BASE,
            "Use --signed with --rust-w3 and ring-mid",
        )
        a.out = a.out or a.panel / "signed-w3"
    if a.shared:
        ev.check(
            not a.rust_w3 and a.profile == "parity-h16",
            "Shared replay requires parity-h16",
        )
        a.out = a.out or a.panel / "h16-shared"
    if a.profile == mma.FIT3:
        a.out = a.out or a.panel / "fit3-mma"
        a.folder = a.folder or a.out
    a.out = a.out or (a.panel / "w3-mma" if a.rust_w3 else OUT)
    folder = a.folder or a.panel / (
        "h16-refit" if a.profile == "polish-h16" else "parity-model"
    )
    print(
        report(
            a.out,
            a.profile,
            folder,
            a.records,
            a.panel,
            git=a.git,
            write=a.write,
            rust_w3=a.rust_w3,
            shared=a.shared,
            signed=a.signed,
            regrade=a.regrade,
        ),
        end="",
    )
