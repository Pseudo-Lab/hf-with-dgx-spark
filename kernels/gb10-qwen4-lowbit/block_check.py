"""Recompute paired DFlash2 projection and search ablations without a GPU."""

import argparse
import csv
import io
import json
from pathlib import Path
from statistics import median

import accelerated_summary as history
import community_summary as community
import evidence as ev
import greedy_check as greedy
import retrieval_check
import search_check

OUT = ev.OUT.parent / "draft-blocks"
PROFILES = (greedy.PROFILE, "compact-fast", "channel-4")
# A and B are the predeclared primary pair. C and D isolate each change.
# E is an independent check on the cost of the extra bits per weight.
METHODS = {
    "A": (None, False),
    "B": (4, True),
    "C": (4, False),
    "D": (None, True),
    "E": (8, True),
}
ORDER = "ABCDEEDCBA"
EVENTS = 12
REPLAYS = 16
SOURCES = search_check.SOURCES - {"search_run.py"} | {
    "greedy_run.py",
    "block_run.py",
    "block_check.py",
}
WIDTH = 7


def size(bits, binary):
    # 5 layers with two 2048x2048 attention and three 6144x2048 MLP matrices.
    replaced = 5 * 2048 * (2 * 2048 + 3 * 6144)
    network = 790_317_568
    if bits:
        network += replaced * bits // 8 + replaced // 128 * 4 - 2 * replaced
    return network + (71_516_160 if binary else 131_112_960)


def counts(row, profile):
    method = row["method"]
    bits, binary = METHODS[method]
    ev.check(
        type(row["binary"]) is bool
        and row["binary"] == binary
        and type(row["block_bits"]) is type(bits)
        and row["block_bits"] == bits
        and row["draft_bytes"] == size(bits, binary)
        and row["packed_layers"] == (20 if bits else 0)
        and row["index_bytes"]
        == (greedy.INDEX_BYTES if profile == greedy.PROFILE else 0)
        and row["prefill_bytes"] == 0,
        "Unmatched projection, head, verifier or memory footprint",
    )
    for key in ("draft_s", "capture_s"):
        ev.check(ev.finite(row[key]) and row[key] > 0, "Invalid setup cost")
    for key in ("before", "after"):
        ev.check(
            set(row[key]) == {"temperature_c", "sm_mhz", "mem_mhz", "power_w"},
            "Missing device telemetry",
        )
    ev.check(
        len(row["draft_us"]) == EVENTS
        and all(ev.finite(t) and t > 0 for t in row["draft_us"]),
        "Invalid graph samples",
    )


def audit_primary(data, control, natural, plain):
    expected = {
        "kmmlu": [ev.fingerprint(row["output"]) for row in natural["answers"]],
        "json": [ev.fingerprint(row["output"]) for row in control["quality"]["checks"]],
    }
    ev.check(data["natural"] == expected, "Natural generation changed")
    ev.check(
        data["limits"] == [greedy.boundary_record(row) for row in plain["cases"]],
        "Boundary state or score changed",
    )
    ev.check(data["forced_sha256"] == ev.fingerprint(plain["forced"]), "Replay changed")


def contrast(a, b):
    left, right = a["public"]["samples"], b["public"]["samples"]
    history.compare_public(b["public"], a["public"], True)
    x, y = (search_check.aggregate(v) for v in (left, right))
    pairs = list(zip(left, right, strict=True))
    return {
        "a_run": a["run"],
        "b_run": b["run"],
        "decode_ratio": y["decode_tok_s"] / x["decode_tok_s"],
        "wall_ratio": y["e2e_tok_s"] / x["e2e_tok_s"],
        "wins_decode": sum(q["decode_tok_s"] > p["decode_tok_s"] for p, q in pairs),
        "wins_wall": sum(q["total_ms"] < p["total_ms"] for p, q in pairs),
        "coverage_changes": sum(q["checked"] != p["checked"] for p, q in pairs),
    }


def analyze(data, reference, control, natural, plain, *, git):
    retrieval_check.provenance(
        data, reference, SOURCES, git, builds=search_check.BUILDS
    )
    profile = data["profile"]
    ev.check(
        profile in PROFILES
        and profile == control["profile"] == plain["profile"]
        and data["draft_revision"] == greedy.DF_ID
        and data["draft_sha256"] == greedy.DF_SHA
        and data["weights"] == ev.fingerprint(control["weights"])
        and data["baseline"] == plain["verified"]
        and data["model_bytes"] == control["model_bytes"] <= data["load_peak"]
        and data["replays"] == REPLAYS,
        "Wrong control or draft",
    )
    runs = data["runs"]
    ev.check(len(runs) == len(ORDER), "Incomplete forward and reverse runs")
    grouped = {name: [] for name in METHODS}
    for i, (method, row) in enumerate(zip(ORDER, runs, strict=True)):
        ev.check(row["run"] == i and row["method"] == method, "Run order changed")
        counts(row, profile)
        ev.check(
            row["traces_sha256"] == ev.fingerprint(control["traces"])
            and row["greedy_traces"]
            == {
                name: ev.fingerprint([x["output"], x["cache"]])
                for name, x in control["traces"].items()
            },
            "Full-score or ID-only trace changed",
        )
        if i == ORDER.rindex("B"):
            audit_primary(row["audit"], control, natural, plain)
        else:
            ev.check("audit" not in row, "Unexpected audit placement")
        community.public(row["public"])
        history.compare_public(row["public"], plain["public"], True)
        history.proposals(row["public"]["samples"], WIDTH, adaptive=True)
        grouped[method].append(row)
    output = {}
    for method, group in grouped.items():
        p, q = group
        shots = [v for r in group for v in r["public"]["samples"]]
        stats = history.proposals(shots, WIDTH, adaptive=True)
        ev.check(
            all(
                a["checked"] == b["checked"]
                for a, b in zip(
                    p["public"]["samples"], q["public"]["samples"], strict=True
                )
            ),
            "Repeated acceptance counts changed",
        )
        result = {
            "draft_bytes": p["draft_bytes"],
            "draft_us": median(p["draft_us"] + q["draft_us"]),
            "median_decode": median(x["decode_tok_s"] for x in shots),
            **search_check.aggregate(shots),
            **stats,
        }
        if method != "A":
            result["pairs"] = [
                contrast(a, b) for a, b in zip(grouped["A"], group, strict=True)
            ]
        output[method] = result
    return output


def summary_table(summary):
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(
        [
            "profile",
            "method",
            "network",
            "search",
            "bytes",
            "draft_us",
            "blocks",
            "accepted",
            "proposals",
            "verified_proposals",
            "median_decode",
            "aggregate_decode",
            "aggregate_wall",
            "ratio_to_A",
            "wins_decode",
            "wins_wall",
        ]
    )
    for profile, rows in summary.items():
        for key, r in rows.items():
            bits, binary = METHODS[key]
            pairs = r.get("pairs", [])
            writer.writerow(
                [
                    profile,
                    key,
                    f"W{bits}A8" if bits else "BF16",
                    "W1A8" if binary else "W2",
                    r["draft_bytes"],
                    round(r["draft_us"], 3),
                    *(
                        r[f]
                        for f in (
                            "blocks",
                            "accepted",
                            "proposals",
                            "verified_proposals",
                        )
                    ),
                    *(
                        round(r[f], 5)
                        for f in ("median_decode", "decode_tok_s", "e2e_tok_s")
                    ),
                    round(r["decode_tok_s"] / rows["A"]["decode_tok_s"], 5),
                    sum(p["wins_decode"] for p in pairs) if pairs else "",
                    sum(p["wins_wall"] for p in pairs) if pairs else "",
                ]
            )
    return buf.getvalue()


def main(args):
    results = {}
    for profile in [args.profile] if args.profile else PROFILES:
        inputs = greedy.controls(
            args.records, args.prior, git=args.git, profile=profile
        )
        doc = ev.read(args.folder / (profile + ".json"))
        results[profile] = analyze(doc, *inputs, git=args.git)
    table = summary_table(results)
    if args.profile is None:
        for name, text in (
            ("summary.json", json.dumps(results, indent=2, allow_nan=False) + "\n"),
            ("summary.csv", table),
        ):
            path = args.folder / name
            if args.write:
                path.write_text(text)
            else:
                ev.check(path.read_text() == text, "Changed proposal summary " + name)
    print(table, end="")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", nargs="?", type=Path, default=OUT)
    cli.add_argument("--records", type=Path, default=ev.OUT)
    cli.add_argument("--prior", type=Path, default=ev.OUT.parent / "accelerated")
    cli.add_argument("--profile", choices=PROFILES)
    cli.add_argument("--git", action="store_true")
    cli.add_argument("--write", action="store_true")
    main(cli.parse_args())
