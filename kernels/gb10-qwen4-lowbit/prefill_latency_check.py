"""Validate the original Transformers traces, prefill route and paired timings."""

import argparse
import csv
import io
import itertools
from pathlib import Path
from statistics import median

import evidence as ev
import expert_check as expert
import long_check
import prefill_tiles_check as tiles
import retrieval_check
import summarize

CAPACITY = 8192
TOKENS = 16
# Each WikiText-2 slice is also present in the longer context study.
CASES = (
    ("short", None, 49, 128),
    ("code", None, 847, 128),
    ("wiki-2k", 1000, 2044, 21),
    ("wiki-4k", 8000, 3969, 128),
    ("wiki-8k", 30000, 8065, 128),
)
METHODS = ("single", "earlier", "tuned")
PACKAGES = (ev.HERE, summarize.ATTN, summarize.RMS)
SOURCES = (
    expert.SOURCES
    | long_check.SOURCES
    | {
        "prefill_tiles_check.py",
        "expert_tiles_check.py",
        "prefill_latency.py",
        "prefill_latency_check.py",
    }
)
OUT = ev.OUT.parent / "prefill-latency"


def order(i, methods=METHODS):
    # Every permutation once. Each method appears twice at each position.
    choices = list(itertools.permutations(methods))
    return list(itertools.chain.from_iterable(choices[i:] + choices[:i]))


def audit_reference(ref, original, git):
    retrieval_check.provenance(ref, original, SOURCES, git, builds=PACKAGES)
    ev.check(ref["phase"] == "reference", "Wrong reference mode")
    for (name, offset, n, count), row in zip(CASES, ref["rows"], strict=True):
        trace = row["trace"]
        ev.check(
            row["name"] == name and trace["prompt"] == n and trace["output"] == count,
            "Wrong reference case",
        )
        ev.cache_size(trace["state"], n + count - 1)
        for digest in (
            row["inputs"],
            row["prefix"],
            trace["output_sha256"],
            trace["prompt_sha256"],
        ):
            ev.sha(digest)
        for field in ("raw_sha256", "scores_sha256"):
            ev.check(len(trace[field]) == 1, "Expected one logit block")
            ev.sha(trace[field][0])
        if offset is None:
            source = original["traces"][name]
            ev.check(
                ev.CASES[name] == (n, row["inputs"])
                and row["prefix"] == ev.fingerprint(source["output"][:TOKENS])
                and trace["output_sha256"] == ev.fingerprint(source["output"])
                and trace["raw_sha256"] == [source["raw_sha256"]]
                and trace["scores_sha256"] == [source["scores_sha256"]]
                and trace["state"] == source["cache"],
                "Changed original Transformers output",
            )
        else:
            ev.check(
                any(x[1:] == (offset, n, count) for x in long_check.CASES),
                "Wrong long context slice",
            )


def schedules(jobs, n):
    ev.check(len(jobs) == 40, "Missing layer")
    for sizes in jobs:
        ev.check(
            len(sizes) == 8
            and all(type(x) is int and 0 <= x <= 4096 for x in sizes[:6])
            and sizes[6] == 8 * n
            and type(sizes[7]) is int
            and (n + 31) // 32 <= sizes[7] <= n,
            "Bad expert schedule",
        )
        one, small, mid, md, large, ld, _, peak = sizes
        ev.check(
            0 < one + small + mid + large
            and one + small + md <= 256
            and (large > 0) == (peak > 80)
            and (ld > 0) == (peak > 32)
            and (mid + large > 0) == (peak > 16)
            and mid >= md,
            "Inconsistent expert counts",
        )


def summarize_row(row, ref, i, methods=METHODS):
    name, _, n, _ = CASES[i]
    ev.check(row["name"] == name, "Missing prompt")
    schedules(row["jobs"], n)
    ev.check(
        row["proof"]
        == [
            {
                "method": k,
                "trace": ev.fingerprint(ref["trace"]),
                "screened": ev.fingerprint(
                    [ref["trace"]["output_sha256"], ref["trace"]["state"]]
                ),
            }
            for k in methods
        ],
        "Full trace mismatch",
    )
    times = row["timed"]
    ev.check([x["method"] for x in times] == order(i, methods), "Changed time order")
    for t in times:
        long_check.sample(t, TOKENS, ref["prefix"])

    def samples(key, field):
        return [t[field] for t in times if t["method"] == key]

    def stats(field):
        medians = [round(median(samples(k, field)), 4) for k in methods]
        result = []
        current = samples(methods[-1], field)
        for other in methods[:2]:
            ratios = [
                a / b for a, b in zip(samples(other, field), current, strict=True)
            ]
            result.extend(
                (
                    round(median(ratios), 5),
                    min(round(x, 5) for x in ratios),
                    max(round(x, 5) for x in ratios),
                    sum(x > 1 for x in ratios),
                )
            )
        return medians + result

    return [name, n, *stats("ttft_ms"), *stats("total_ms")]


def report(data, ref, base, control, git):
    audit_reference(ref, base, git)
    retrieval_check.provenance(data, base, SOURCES, git, builds=PACKAGES)
    tiles.builds(data)
    ev.check(
        data["phase"] == "model"
        and data["reference"] == ref["verified"]
        and data["build"] == ref["build"]
        and data["sources"] == ref["sources"],
        "Different experiment or source",
    )
    ev.check(
        data["weights"] == ev.fingerprint(control["weights"])
        and data["experts"] == expert.compact_footprint(0, data["pairs"])["experts"]
        and data["extra"] == expert.expert_bytes(True) - expert.COUNT,
        "Unexpected target or control storage",
    )
    return table(data, ref, METHODS)


def table(data, ref, methods):
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    fields = [
        *methods,
        *(
            m + "_" + k
            for m in methods[:2]
            for k in ("over_" + methods[-1], "min", "max", "wins_for_" + methods[-1])
        ),
    ]
    w.writerow(
        [
            "case",
            "tokens",
            *(f + "_" + k for f in ("ttft_ms", "total_ms") for k in fields),
        ]
    )
    for i, (row, orig) in enumerate(zip(data["rows"], ref["rows"], strict=True)):
        w.writerow(summarize_row(row, orig, i, methods))
    return out.getvalue()


def main(a):
    control = ev.read(a.records / "lossless-plus.json")
    base = ev.read(a.records / "reference.json")
    ev.validate(control, base)
    ref = ev.read(a.folder / "reference.json")
    data = ev.read(a.folder / "model.json")
    table = report(data, ref, base, control, a.git)
    if a.long is not None:
        earlier = ev.read(a.long / "reference.json")
        long_check.audit(earlier, earlier, base, git=a.git)
        for (_, offset, n, steps), row in zip(CASES, ref["rows"], strict=True):
            if offset is None:
                continue
            index = next(
                i for i, c in enumerate(long_check.CASES) if c[1:] == (offset, n, steps)
            )
            ev.check(
                earlier["rows"][index]["trace"] == row["trace"],
                "Different long context control",
            )
    path = a.folder / "summary.csv"
    if a.write:
        path.write_text(table)
    else:
        ev.check(path.read_text() == table, "Regenerate the comparison table")
    print(table, end="")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=OUT)
    p.add_argument("--records", type=Path, default=ev.OUT)
    p.add_argument("--long", type=Path)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    main(p.parse_args())
