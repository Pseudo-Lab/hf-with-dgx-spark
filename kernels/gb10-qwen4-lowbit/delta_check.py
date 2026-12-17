"""Verify A/B projection measurements against the prior Rust PLE captures."""

import argparse
import csv
import io
from math import isfinite
from pathlib import Path
from statistics import median

import dash_check as dash
import dash_inputs as spec
import evidence as ev
import ple_check as ple
import retrieval_check
import search_check

ARMS = ("triton", "rust")
CLOCKS = (ARMS + ARMS[::-1]) * 10
ORDER = tuple(ARMS[int(s == "B")] for s in "ABBABAAB" * 2)
WIDTHS = ple.WIDTHS
SOURCES = ple.SOURCES | {"delta_probe.py", "delta_check.py"}


def prior(folder, records, git):
    base, mixer = ple.prior(folder, records, git)
    old = ev.read(folder / "ple.json")
    ple.audit(old, base, mixer, git)
    return base, old


def histories(calls, arm):
    ev.check(arm in ARMS, "Missing DeltaNet arm")
    # One trace per captured graph, no warmups. All 23 slabs use PLE.
    passes = sum(max(1, n // 16) for n in WIDTHS)
    ev.check(
        len(calls) == passes * (32 if arm == "rust" else 2)
        and calls.count("delta_ab") == passes * (30 if arm == "rust" else 0)
        and [c for c in calls if c != "delta_ab"]
        == ["ple_grams", "ple_residual"] * passes,
        "Unexpected A/B capture",
    )


def probe(n, record):
    hashes = []
    for field in ("first", "changed"):
        p = record[field]
        ev.check(
            p.keys() == {"torch", *ARMS} and len(set(p.values())) == 1,
            "Changed A/B projection",
        )
        ev.sha(p["torch"])
        hashes.append(p["torch"])
    ev.check(hashes[0] != hashes[1], "Stale A/B graph")
    times = record["times_us"]
    ev.check(
        tuple(k for k, _ in times) == CLOCKS
        and all(type(t) is float and t > 0 and isfinite(t) for _, t in times),
        "Expected 20 alternating A/B pairs",
    )
    old, new = [median(t for k, t in times if k == arm) / 30 for arm in ARMS]
    return {"width": n, "triton_us": old, "rust_us": new, "ratio": old / new}


def audit(data, control, prior_run, git):
    retrieval_check.provenance(data, control, SOURCES, git, builds=search_check.BUILDS)
    ev.check(
        len({b["kernel"]["commit"] for b in data["build"].values()}) == 1
        and data["reference"] == prior_run["verified"]
        and data["prompts"] == prior_run["prompts"]
        and data["draft_bytes"] == prior_run["draft_bytes"]
        and data["traces"] == prior_run["traces"]
        and data["delta_bytes"] == 7864320
        and tuple(data["widths"]) == WIDTHS
        and data["proof"].keys()
        == data["probe64"].keys()
        == data["captures"].keys()
        == set(ARMS),
        "New model, prompts or graphs",
    )
    for mode in ARMS:
        histories(data["captures"][mode], mode)
        for field in ["proof", "probe64"]:
            ev.check(
                data[field][mode] == prior_run[field]["ple"],
                "Changed control tokens, logits or cache",
            )
    control_row = next(r for r in prior_run["runs"] if r["method"] == "ple")
    for run in data["runs"]:
        ev.check(
            run["rust_ple"] is True
            and run["rust_delta"] is (run["method"] == "rust")
            and all(
                run[k] == control_row[k]
                for k in ("expert_tiles", "attn_tiles", "rust_mixer")
            )
            and run["samples"].keys() == spec.LIMITS.keys(),
            "Changed A/B or mixer geometry",
        )
        for task, row in run["samples"].items():
            ple.clocks(row, control_row["samples"][task])
    ev.check(
        data["probe"].keys() == {str(n) for n in range(1, 17)}, "Missing DeltaNet width"
    )
    isolated = [probe(n, data["probe"][str(n)]) for n in range(1, 17)]
    return ple.timing(data["runs"], ARMS, ORDER), isolated


def report(folder, records, git, write):
    rows, isolated = audit(
        ev.read(folder / "delta.json"), *prior(folder, records, git), git
    )
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    path = folder / "delta.csv"
    if write:
        path.write_text(buf.getvalue())
    ev.check(path.read_bytes() == buf.getvalue().encode(), "Stale DeltaNet report")
    blocks = io.StringIO()
    writer = csv.DictWriter(blocks, fieldnames=list(isolated[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(isolated)
    path = folder / "delta-block.csv"
    if write:
        path.write_text(blocks.getvalue())
    ev.check(
        path.read_bytes() == blocks.getvalue().encode(),
        "Stale isolated DeltaNet measurements",
    )
    return blocks.getvalue() + buf.getvalue()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=dash.OUT)
    p.add_argument("--records", type=Path, default=ev.OUT)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    print(report(a.folder, a.records, a.git, a.write), end="")
