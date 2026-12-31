"""Bound seven-token suffix reuse on already generated answers, without a GPU.

Public records contain offsets and counts only. To regenerate the sparse rows,
supply --private with the directory containing holdout/<profile>.json.
"""

import argparse
import csv
import hashlib
import importlib.util
import io
import json
from pathlib import Path

import evidence as ev
import holdout
import paired
import summarize

SOURCE = ev.HERE / "torch-ext" / "gb10_qwen4_lowbit" / "suffix.py"
COMMIT = "b14d3de351ee8e0d7fbd6da183745a006736d558"
SHA = "46c26c13225f33091ca9b6fb42a573b6ddf666b6321c9e7e25531659dca6b085"
FOLDER = ev.OUT.parent / "suffix-limit"


def matcher():
    ev.check(
        hashlib.sha256(SOURCE.read_bytes()).hexdigest() == SHA, "Changed suffix policy"
    )
    spec = importlib.util.spec_from_file_location("suffix", SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Suffix


def scan(ids, row, policy):
    """Offer the policy every possible starting point, with no confidence gate."""
    ev.check(
        type(ids) is list
        and len(ids) == row["length"]
        and all(type(x) is int and 0 <= x < ev.V for x in ids)
        and not any(x in ev.EOS for x in ids[:-1])
        and (ids[-1] in ev.EOS) == row["eos"]
        and ev.fingerprint(ids) == row["output_sha256"],
        "Different generated sequence",
    )
    index = policy()
    events = []
    history = []
    for n in range(1, len(ids)):
        history.append(ids[n - 1])
        proposal = index.continuation(history, holdout.LIMITS[row["task"]] - n - 1)
        if not proposal:
            continue
        hits = 0
        for guess, actual in zip(proposal, ids[n : n + len(proposal)]):
            if guess != actual or actual in ev.EOS:
                break
            hits += 1
        events.append([n, len(proposal), hits])
    return events


def regenerate(private, histories):
    policy = matcher()
    sparse = {}
    for profile in paired.INTERNAL:
        values = ev.read(private / "holdout" / (profile + ".json"))
        rows = histories[profile]["results"]
        sparse[profile] = [
            [i, events]
            for i, (ids, row) in enumerate(zip(values, rows, strict=True))
            if (events := scan(ids, row, policy))
        ]
    return sparse


def bounds(events, length, limit):
    """Maximize copied matches and proposals separately over nonoverlapping steps."""
    last = 15
    for n, width, hits in events:
        ev.check(
            all(type(x) is int for x in (n, width, hits))
            and last < n
            and 4 <= width <= min(7, limit - n - 1)
            and 0 <= hits <= width
            and n + hits < length,
            "Invalid candidate window",
        )
        last = n

    # Real decoding can skip *more* than one token between attempts. Even
    # with perfect hindsight each attempt consumes hits plus a correction
    # or bonus token. MTP still computes the first proposal.
    matched = [0] * (length + 1)
    copied = [0] * (length + 1)
    at = {n: (width, hits) for n, width, hits in events}
    for n in range(length - 1, 0, -1):
        matched[n] = matched[n + 1]
        copied[n] = copied[n + 1]
        if n in at:
            width, hits = at[n]
            after = n + hits + 1
            matched[n] = max(matched[n], max(0, hits - 1) + matched[after])
            copied[n] = max(copied[n], width - 1 + copied[after])
    return matched[1], copied[1]


def summarize_hits(profile, records, sparse):
    windows = {}
    last = -1
    for i, hits in sparse:
        ev.check(
            type(i) is int and last < i < len(records) and type(hits) is list and hits,
            "Out-of-order or empty hit list",
        )
        windows[i] = hits
        last = i
    totals = []
    for task in ("all", *holdout.LIMITS):
        values = []
        for i, row in enumerate(records):
            if task != "all" and task != row["task"]:
                continue
            n = row["length"]
            events = windows.get(i, [])
            matched, copied = bounds(events, n, holdout.LIMITS[row["task"]])
            values.append((n, len(events), matched, copied))
        if values:
            lengths, candidates, matched, proposals = zip(*values, strict=True)
            totals.append(
                {
                    "profile": profile,
                    "task": task,
                    "requests": len(values),
                    "tokens": sum(lengths),
                    "candidate_answers": sum(x > 0 for x in candidates),
                    "matching_answers": sum(x > 0 for x in matched),
                    "offsets": sum(candidates),
                    "max_matched": sum(matched),
                    "max_proposed": sum(proposals),
                    "largest_per_answer": max(matched),
                }
            )
    return totals


def compute(histories, hits):
    ev.check(set(hits) == set(paired.INTERNAL), "Missing or extra suffix profile")
    ev.check(hits["reference"] == hits["lossless-plus"], "Different exact replay")
    return [
        summary
        for name in paired.INTERNAL
        for summary in summarize_hits(name, histories[name]["results"], hits[name])
    ]


def export(folder, *, git, private, write):
    histories = paired.load(ev.OUT.parent, git=git)
    if git:
        ev.check(summarize.historical(COMMIT, SOURCE) == SHA, "Wrong suffix source")
    if write:
        ev.check(private is not None, "Writing requires local token traces")
        folder.mkdir(parents=True, exist_ok=True)
    receipt = folder / "hits.json"
    hits = (
        ev.read(receipt)["windows"]
        if private is None
        else regenerate(private, histories)
    )
    rows = compute(histories, hits)
    doc = {
        "commit": COMMIT,
        "matcher_sha256": SHA,
        "holdout": {k: histories[k]["verified"] for k in paired.INTERNAL},
        "windows": hits,
    }
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    for path, output in [
        (receipt, json.dumps(doc, separators=(",", ":"), allow_nan=False) + "\n"),
        (folder / "summary.csv", buffer.getvalue()),
    ]:
        if write:
            path.write_text(output)
        ev.check(path.read_text() == output, "Stale " + path.name)
    print(buffer.getvalue(), end="")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path, nargs="?", default=FOLDER)
    cli.add_argument("--private", type=Path)
    cli.add_argument("--write", action="store_true")
    cli.add_argument("--git", action="store_true")
    args = cli.parse_args()
    export(args.folder, git=args.git, private=args.private, write=args.write)
