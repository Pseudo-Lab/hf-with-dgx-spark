"""Verify the shared-input comparison at 40 layers and across all public prompts."""

import argparse
import csv
import io
import json
from pathlib import Path
from statistics import median

import accelerated_summary as history
import attention_tiles_check as previous
import block_check
import community_summary as community
import evidence as ev
import lane_check
import retrieval_check
import search_check

OUT = ev.OUT.parent / "shared-output"
SOURCES = (
    block_check.SOURCES
    | lane_check.SOURCES
    | {"attention_tiles_check.py", "output_run.py", "output_check.py"}
)
MODES = ("lane", "old2", "old8", "share2", "share8")
ORDER = "ABBA"
SHAPE = (2048, 4096)
WARM = 10
GROUPS = {
    "linear": ("linear_attn", "out_proj", [n for n in range(40) if n % 4 != 3]),
    "sparse": ("self_attn", "o_proj", list(range(3, 40, 4))),
}
ROUNDS = 20


def schedule():
    rows = []
    for step in range(ROUNDS // 2):
        base = list(MODES)
        i = step % len(base)
        order = base[i:] + base[:i]
        rows.extend([order, order[::-1]])
    return rows


def tiles(data, reference, *, git):
    retrieval_check.provenance(data, reference, SOURCES, git, builds=(ev.HERE,))
    old = ev.read(previous.OUT / "tiles.json")["groups"]
    ev.check(
        data["order"] == schedule()
        and data["replays"] == lane_check.REPEATS
        and data["warmup"] == WARM
        and data["groups"].keys() == GROUPS.keys(),
        "Changed projection comparison",
    )
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(
        [
            "operation",
            "layers",
            *(m + "_us" for m in MODES),
            "old_over_shared",
            "wins",
            "lane_over_shared",
            "lane_wins",
        ]
    )
    for name, (_, key, layers) in GROUPS.items():
        d = data["groups"][name]
        n = len(layers)
        ev.check(
            d["layers"] == layers
            and len(d["source"]) == n
            and d["ms"].keys() == d["after"].keys() == set(MODES),
            "Changed layer set",
        )
        for digest in d["source"] + [d["input"], d["expected"]]:
            ev.sha(digest)
        # Match previously archived layers wherever they overlap.
        known = old[key]
        ev.check(
            [d["source"][layers.index(i)] for i in known["layers"]]
            == known["source"][key],
            "Different checkpoint",
        )
        ev.check(
            d["shared"] == d["prior"] == ev.fingerprint(d["source"]),
            "Changed packed weights",
        )
        times = d["ms"]
        for mode in MODES:
            ev.check(d["after"][mode] == d["expected"], "Changed BF16 output bits")
            ev.check(
                len(times[mode]) == ROUNDS
                and all(ev.finite(v) and v > 0 for v in times[mode]),
                "Invalid CUDA events",
            )
        speed, *_, wins = previous.contrast(times["old2"], times["share8"])
        gain, *_, more = previous.contrast(times["lane"], times["share8"])
        writer.writerow(
            [
                key,
                n,
                *(
                    round(1000 * median(times[m]) / n / lane_check.REPEATS, 5)
                    for m in MODES
                ),
                speed,
                wins,
                gain,
                more,
            ]
        )
    return buf.getvalue()


def full(data, reference, plain, *, git):
    retrieval_check.provenance(
        data, reference, SOURCES, git, builds=search_check.BUILDS
    )
    runs = data["runs"]
    ev.check(
        data["baseline"] == plain["verified"] and len(runs) == len(ORDER),
        "Changed control or number of runs",
    )
    merged = {"A": [], "B": []}
    for i, (run, key) in enumerate(zip(runs, ORDER, strict=True)):
        share = key == "B"
        fn = "attn_out_shared" if share else "attn_out_d1"
        ev.check(
            run["method"] == key
            and run["run"] == i
            and run["dispatch"] == {fn: 40}
            and run["shared"] is share,
            "Expected the selected kernel at all 40 layers",
        )
        ev.check(
            run["trace"] == ev.fingerprint(reference["traces"])
            and run["screened"]
            == {
                k: ev.fingerprint([v["output"], v["cache"]])
                for k, v in reference["traces"].items()
            },
            "Changed scores, tokens or cache",
        )
        trial = run["public"]
        community.public(trial)
        history.compare_public(trial, plain["public"], True)
        history.proposals(trial["samples"], 0)
        merged[key].extend(trial["samples"])
    summary = {k: search_check.aggregate(rows) for k, rows in merged.items()}
    ab = []
    for m, n in ((0, 1), (3, 2)):
        left, right = [runs[i]["public"]["samples"] for i in (m, n)]
        pairs = list(zip(left, right, strict=True))
        for a, b in pairs:
            ev.check(
                a["ids_sha256"] == b["ids_sha256"]
                and a["output_sha256"] == b["output_sha256"],
                "Unpaired responses",
            )
        a, b = map(search_check.aggregate, (left, right))
        ab.append(
            {
                "control": m,
                "candidate": n,
                "decode_ratio": b["decode_tok_s"] / a["decode_tok_s"],
                "wall_ratio": b["e2e_tok_s"] / a["e2e_tok_s"],
                "wins": sum(y["decode_tok_s"] > x["decode_tok_s"] for x, y in pairs),
                "wins_wall": sum(y["total_ms"] < x["total_ms"] for x, y in pairs),
            }
        )
    return {
        "methods": summary,
        "pairs": ab,
        "decode_ratio": summary["B"]["decode_tok_s"] / summary["A"]["decode_tok_s"],
        "wall_ratio": summary["B"]["e2e_tok_s"] / summary["A"]["e2e_tok_s"],
    }


def compare(path, report, write):
    if write:
        path.write_text(report, encoding="utf-8")
    ev.check(path.read_text(encoding="utf-8") == report, f"Stale {path.name}")
    print(report, end="")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", nargs="?", type=Path, default=OUT)
    p.add_argument("--records", type=Path, default=ev.OUT)
    p.add_argument("--prior", type=Path, default=ev.OUT.parent / "accelerated")
    p.add_argument("--full", action="store_true")
    p.add_argument("--write", action="store_true")
    p.add_argument("--git", action="store_true")
    a = p.parse_args()
    ref = ev.read(a.records / "reference.json")
    ev.validate(ref, ref)
    compare(
        a.folder / "tiles.csv",
        tiles(ev.read(a.folder / "tiles.json"), ref, git=a.git),
        a.write,
    )
    if a.full:
        import greedy_check

        _, _, _, baseline = greedy_check.controls(a.records, a.prior, git=a.git)
        final = full(ev.read(a.folder / "model.json"), ref, baseline, git=a.git)
        compare(
            a.folder / "summary.json",
            json.dumps(final, indent=2, allow_nan=False) + "\n",
            a.write,
        )
