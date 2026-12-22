"""Validate the first cross-row effect and all twenty QSA reuse boundaries."""

import argparse
import json
from pathlib import Path

import attention_prefix_check as scan
import evidence as ev

OUT = scan.OUT.parent / "route-origin"
LENGTH = 30720
PREFIX = LENGTH - 16
PACKAGES = "cef77da60dee70fa5708bbd579540fc1974b6543"
TRACE = {
    "5000": "3b5162d0844ce60dedbdb1e1b7e60ba3ee712d044c49b7de5dcf9216922bd505",
    "100000": "09ce50d65ccf0885f503a8c7582e2ed35bae6a96cfab795aa113523a8cd22b7c",
}
EXPERT = {"x": 2048, "gates": 8, "ids": 8, "stamps": 8, "y": 2048}
QSA = {"q": 4096, "k": 512, "v": 512, "mask": LENGTH // 128, "out": 4096}


def mode(count, rank):
    # Must mirror the two projected reductions in src/reuse.rs.
    ev.check(0 <= rank < count <= LENGTH, "Invalid position within an expert")
    i = rank // 8 % 4
    first = i if i < 3 else 0
    if count <= 1:
        return 1
    if count <= 16:
        return 2
    if count <= 19:
        return 4 + i
    if count <= 21:
        return 8 + i % 2
    if count <= 32:
        return 12 + first
    if count <= 64:
        return 16 + i % 2
    return 20 + first if count <= 80 else 24


def check_diffs(values, sizes):
    ev.check(values.keys() == sizes.keys(), "Wrong components")
    for k, width in sizes.items():
        start, rows, words = values[k]
        ev.check(
            all(type(v) is int for v in values[k])
            and 0 <= start <= LENGTH
            and 0 <= rows <= max(0, PREFIX - start)
            and (start < PREFIX) == (rows > 0)
            and rows <= words <= rows * width,
            "Invalid prefix difference counts",
        )


def audit(trace, reference, offset):
    ev.check(len(trace["routed"]) == 40 and len(trace["qsa"]) == 10, "Missing layers")
    for item in trace["routed"]:
        check_diffs(item, EXPERT)
    for item in trace["qsa"]:
        check_diffs(item, QSA)
    effects = trace["effects"]
    indices = [e["layer"] for e in effects]
    first = next(i for i, v in enumerate(trace["routed"]) if v["y"][1])
    ev.check(
        indices == sorted(set(indices))
        and indices[0] == first == trace["intervention"]
        and all(
            all(row[k][0] >= PREFIX for k in ("x", "gates", "ids"))
            for row in trace["routed"][: first + 1]
        ),
        "Premature hidden-state or routing change",
    )
    for idx, e in zip(indices, effects, strict=True):
        r = trace["routed"][idx]
        ev.check(
            0 < e["rows"] <= min(r["y"][1], r["stamps"][1])
            and max(r["y"][0], r["stamps"][0]) <= e["first"] < PREFIX
            and e["modes"],
            "No changed projection type",
        )
        for row in e["modes"]:
            ev.check(
                0 <= row["slot"] < 8 and 0 <= row["expert"] < 256, "Wrong routing slot"
            )
            for arm in ("original", "edited"):
                count, pos, kind = row[arm]
                ev.check(mode(count, pos) == kind, "Inconsistent reduction tag")
            ev.check(row["original"][2] != row["edited"][2], "Unchanged reduction")
    event = effects[0]
    effect = event["labels_only"]
    layer = trace["routed"][first]
    ev.check(
        effect["restored_anchor"] is True
        and effect["same_changed_rows"] is True
        and effect["to_anchor"] == layer["y"]
        and effect["to_edit"][1:] == [0, 0]
        and effect["to_edit"][0] >= PREFIX
        and event["rows"] == layer["y"][1]
        and event["first"] == layer["y"][0],
        "Labels alone did not reproduce the first complete prefix difference",
    )
    # Compare raw attention inputs including the sparse membership words.
    # Each key/value, query or mask change invalidates its own 128-token tile.
    cut = [
        min(q[x][0] for x in ("q", "k", "v", "mask")) // 128 * 128 for q in trace["qsa"]
    ]
    ev.check(
        set(trace["proofs"]) == {"anchor", "tail16"}, "Missing label-control generation"
    )
    for arm, trial in zip(scan.ORDER, reference["passes"], strict=True):
        rows = {v["case"]: v for v in trial["records"]}
        ev.check(
            all(rows[k]["proof"] == v for k, v in trace["proofs"].items()),
            "Changed generation",
        )
        if arm in "CD":
            observed = rows["tail16"]["qsa"]
            ev.check(
                [w["rows"] for w in observed] == cut
                and [w["layer"] for w in observed] == list(scan.QSA),
                "Changed reuse frontier",
            )
    ev.check(ev.fingerprint(trace) == TRACE[offset], "Changed raw capture")
    return {
        "layer": first,
        "schedule_rows": layer["stamps"][1],
        "output_delta": layer["y"],
        "modes": event["modes"],
        "verified_labels_only": True,
        "first_qsa_rows": cut,
        "share": sum(cut) / (LENGTH * len(cut)),
        "downstream_events": indices[1:],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    scan.args(p)
    p.add_argument("folder", type=Path, nargs="?", default=OUT)
    p.add_argument("--prefix", type=Path, default=scan.OUT)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    ref = ev.read(a.prefix / "channel4.json")
    scan.audit(ref, *scan.references(a, "channel4"), "channel4", a.git)
    ev.check(
        all(v["kernel"]["commit"] == PACKAGES for v in ref["build"].values()),
        "Changed kernel build",
    )
    summary = {}
    for offset in TRACE:
        raw = ev.read(a.folder / (offset + ".json"))
        summary[offset] = audit(raw, ref["families"][f"{LENGTH}-{offset}"], offset)
        print(offset, summary[offset]["output_delta"], summary[offset]["share"])
    path = a.folder / "summary.json"
    data = json.dumps(summary, allow_nan=False, indent=2, sort_keys=True) + "\n"
    if a.write:
        path.write_text(data)
    ev.check(path.read_text() == data, "Stale causal summary")


if __name__ == "__main__":
    main()
