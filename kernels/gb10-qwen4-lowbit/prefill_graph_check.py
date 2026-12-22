"""Verify prefill replays, fresh activations, cached states and two full decodes."""

import argparse
import csv
import io
from math import ceil, isfinite
from pathlib import Path
from statistics import median

import dash_check
import evidence as ev
import retrieval_check
import search_check
import summarize

SOURCES = dash_check.SOURCES | {"prefill_graph_check.py", "prefill_graph_run.py"}
OUT = ev.OUT.parent / "prefill-graph"
PROFILES = ("reference", "ring-mid")
PACKED = ("microscale", "spread4", "blend4")
WIDTHS = (49, 847, 13, 32, 96, 192, 255, 256, 384, 512, 1024, 1536, 2048)
ARMS = ("eager", "graph")
ORDER = ARMS + ARMS[::-1] + ARMS[::-1] + ARMS
SCHEDULE = tuple(
    (j, method)
    for i, j in enumerate((0, 1, 2, 0, 1, 2))
    for method in (ARMS if i % 2 == 0 else ARMS[::-1])
)


def sources(profile):
    if profile in PACKED:
        import packed_queue_check as queue

        return SOURCES | queue.sources(profile)
    return SOURCES


def prior(records, pair, profile, git):
    if profile in PACKED:
        import packed_queue_check as queue

        args = argparse.Namespace(
            records=records,
            parity=pair,
            panel=pair.parent / "holdout",
            micro=pair.parent / "microscale",
            git=git,
        )
        ref, ctrl, _, cache = queue.references(args, profile)
        ev.check(ctrl["profile"] == profile, "Wrong classic control")
        return ref, ctrl, cache
    ev.check(profile in PROFILES, "Unknown prefill profile")
    ref = ev.read(records / "reference.json")
    control = ref if profile == "reference" else ev.read(pair / "ring-mid.json")
    ev.validate(control, ref)
    if control is not ref:
        summarize.sources(control, git)
    return ref, control, None if control is ref else control["cache"]["sha256"]


def validate_width(n, row):
    ev.check(
        row["device_jobs"] == 40
        and type(row["allocated_delta"]) is int
        and type(row["prepare_ns"]) is int
        and row["prepare_ns"] > 0,
        "Incomplete preflight",
    )
    for key, count in (("ordinary", 3), ("preflight", 5)):
        expected = {"equations": 30 * count, "solve": 30 * count} if n >= 256 else {}
        ev.check(row[key] == expected, "Missing DeltaNet calls")
    gold = row["eager"]
    ev.check(
        len(row["ids"]) == len(set(row["ids"])) == len(gold) == 3
        and len({t["logits"] for t in gold}) == len({t["features"] for t in gold}) == 3,
        "Stale or repeated prefill",
    )
    for digest, item in zip(row["ids"], gold, strict=True):
        ev.sha(digest)
        ev.sha(item["logits"])
        ev.sha(item["features"])
        ev.cache_size(item["cache"], n)
    ev.check(
        row["replays"] == [gold[j] for j in (2, 0, 1, 2, 1, 0)], "Stale replay state"
    )
    clocks = {arm: [] for arm in ARMS}
    ev.check(len(row["samples"]) == len(SCHEDULE), "Missing timing")
    for (j, arm, t, proof), expected in zip(row["samples"], SCHEDULE, strict=True):
        ev.check(
            (j, arm) == expected
            and type(j) is int
            and type(t) is int
            and t > 0
            and proof == ev.fingerprint(gold[j]),
            "Changed pairing or prompt result",
        )
        clocks[arm].append(t / 1e6)
    a, b = (median(clocks[k]) for k in ARMS)
    setup = row["prepare_ns"] / 1e6
    return {
        "n": n,
        "eager_ms": a,
        "graph_ms": b,
        "ratio": a / b,
        "faster": sum(x > y for x, y in zip(*clocks.values(), strict=True)),
        "pairs": len(clocks["eager"]),
        "prepare_ms": setup,
        "allocated_delta": row["allocated_delta"],
        "amortized_requests": ceil(setup / (a - b)) if a > b else None,
    }


def generation(g, control):
    expected = control["traces"]
    ev.check(g["traces"] == {arm: expected for arm in ARMS}, "Changed 128-token trace")
    ev.check(tuple(v["method"] for v in g["runs"]) == ORDER, "Different crossover")
    for item in g["runs"]:
        ev.check(
            item["trace"] == ev.fingerprint(expected)
            and item["samples"].keys() == expected.keys(),
            "Missing control",
        )
        for task, sample in item["samples"].items():
            ev.check(
                sample["output"] == expected[task]["output"][:32]
                and all(
                    type(sample[k]) is float and isfinite(sample[k]) and sample[k] > 0
                    for k in ("ttft_ms", "total_ms", "decode_tok_s")
                )
                and sample["ttft_ms"] + 31000 / sample["decode_tok_s"]
                <= sample["total_ms"] + 1e-6,
                "Different timed result",
            )
    rows = []
    for task in expected:
        for arm in ARMS:
            samples = [
                row["samples"][task] for row in g["runs"] if row["method"] == arm
            ]
            rows.append(
                {
                    "task": task,
                    "method": arm,
                    "trials": len(samples),
                    **{
                        k: median(s[k] for s in samples)
                        for k in ("ttft_ms", "total_ms", "decode_tok_s")
                    },
                }
            )
    return rows


def verify(data, ref, control, cache, *, git):
    retrieval_check.provenance(
        data, ref, sources(control["profile"]), git, builds=search_check.BUILDS
    )
    ev.check(
        data["profile"] == control["profile"]
        and data["control"] == ev.fingerprint(control)
        and data["cache"] == cache
        and data["draft_bytes"] == 581592576
        and len({p["kernel"]["commit"] for p in data["build"].values()}) == 1,
        "Different weights or build",
    )
    rows = data["widths"]
    ev.check(list(rows) == list(map(str, WIDTHS)), "Wrong prompt widths")
    for k in ("short", "code"):
        gold = ref["timing"]["cases"][k]
        ev.check(
            rows[str(gold["prompt_tokens"])]["ids"][0] == gold["ids_sha256"],
            "Different prompt",
        )
    return (
        [validate_width(n, rows[str(n)]) for n in sorted(WIDTHS)],
        generation(data["generation"], control),
    )


def report(folder, records, pair, *, git, write, packed=False):
    groups = ([], [])
    for profile in PACKED if packed else PROFILES:
        data = ev.read(folder / (profile + ".json"))
        rows = verify(data, *prior(records, pair, profile, git), git=git)
        for bucket, items in zip(groups, rows, strict=True):
            bucket.extend({"profile": profile, **item} for item in items)
    for name, items in zip(("widths", "generate"), groups, strict=True):
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=list(items[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(items)
        dst = folder / (name + ".csv")
        if write:
            dst.write_text(buf.getvalue(), encoding="utf-8")
        ev.check(dst.read_bytes() == buf.getvalue().encode(), "Stale prefill report")
        print(buf.getvalue(), end="")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", nargs="?", type=Path)
    p.add_argument("--packed", action="store_true")
    p.add_argument("--records", type=Path, default=ev.OUT)
    p.add_argument("--pair", type=Path, default=OUT.parent / "parity-model")
    p.add_argument("--write", action="store_true")
    p.add_argument("--git", action="store_true")
    a = p.parse_args()
    report(
        a.folder or (OUT.parent / "packed-graph" if a.packed else OUT),
        a.records,
        a.pair,
        git=a.git,
        write=a.write,
        packed=a.packed,
    )
