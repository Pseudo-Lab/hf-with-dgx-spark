"""Check new long-context suffix samples against native Qwen4 traces offline."""

import argparse
import csv
import io
from pathlib import Path
from statistics import median

import dash_check as dash
import evidence as ev
import ranked_inputs as text
import retrieval_check
import search_check

OUT = ev.OUT.parent / "ranked-suffix"
SOURCES = dash.SOURCES | {
    "ranked_inputs.py",
    "ranked_suffix_run.py",
    "ranked_suffix_check.py",
}
PLAN = ("mtp", "mixer", "mixer", "mtp")
WIDE = (16, 32, 64, 128)


def proof(result, cap):
    ev.check(result.keys() == set(text.rows(cap)), "Incomplete tasks")
    for task, s in result.items():
        n = s["tokens"]
        ev.check(
            type(n) is int
            and 2 <= n <= text.MAXIMUM[task]
            and type(s["eos"]) is bool
            and (s["eos"] or n == text.MAXIMUM[task]),
            "Unexpected stop",
        )
        for field in ("logits", "output"):
            ev.sha(s[field])
        ev.cache_size(s["cache"], text.LENGTH[cap] + n - 1)


def samples(runs, cap, control, native):
    plan = ("reference",) if native else PLAN
    check_runs(runs, control, native, plan)


def check_runs(runs, control, native, plan):
    ev.check([r["method"] for r in runs] == list(plan), "Wrong crossover order")
    seen = {}
    for run in runs:
        mode = run["method"]
        ev.check(run["samples"].keys() == control.keys(), "Missing timed result")
        for task, row in run["samples"].items():
            ref = control[task]
            n = ref["tokens"]
            f, l, t = [row[k + "_ns"] for k in ("first", "last", "total")]
            ev.check(
                row["output"] == ref["output"]
                and row["cache"] == (None if native else ev.fingerprint(ref["cache"]))
                and row["tokens"] == n
                and all(type(v) is int for v in (f, l, t))
                and 0 < f < l <= t,
                "Wrong output or clock",
            )
            ledger = row["events"]
            dash.events(ledger, n, text.MAXIMUM[task], mode)
            if mode == "mixer":
                dash.panel_events(row, mode)
                blocks = row["series_blocks"]
                ev.check(
                    type(blocks) is int
                    and sum(v[0] >= 31 for v in ledger)
                    <= blocks
                    <= sum(v[0] >= 15 for v in ledger),
                    "Invalid series count",
                )
            else:
                ev.check(
                    not {"series_blocks", "wide_projected"}.intersection(row),
                    "Unexpected suffix",
                )
            key = task, mode
            schedule = (ledger, row.get("series_blocks"))
            ev.check(
                seen.setdefault(key, schedule) == schedule, "Changed proposal schedule"
            )


def placement(layout, cap):
    ev.check(
        layout["capacity"] == cap
        and layout["depth"] == 7
        and layout["expert_tiles"] == [8, 32, 32, 32]
        and layout["attn_tiles"] == [16, 32, 32, 32]
        and layout["mixer"] == [False, True, True, True]
        and all(type(k) is bool for k in layout["mixer"])
        and layout["gate_kv"] == 50
        and layout["head"] == 271173632
        and layout["retained"] == 3196059648,
        "Wrong linked verification setup",
    )
    # Per block creation there are two warmups and one graph capture.
    # Count sparse kernels per attention width, excluding other widths.
    expected = 10 * 3 * (1 + sum(k // 8 for k in WIDE))
    ev.check(
        type(layout["ranked_eights"]) is int and layout["ranked_eights"] >= expected,
        "Ranked graph capture missing",
    )


def verify(data, base, ref, cap, *, git):
    native = ref is None
    retrieval_check.provenance(data, base, SOURCES, git, builds=search_check.BUILDS)
    ev.check(
        len({b["kernel"]["commit"] for b in data["build"].values()}) == 1
        and data["capacity"] == cap
        and data["prompts"] == text.metadata(cap)
        and data["mode"] == ("reference" if native else "mixer")
        and data["traces"] == ev.fingerprint(base["traces"])
        and data["reference"] == (None if native else ref["verified"])
        and type(data["peak"]) is int
        and data["peak"] > 0,
        "Wrong source, prompt or capacity",
    )
    proofs = data["proof"]
    if native:
        ev.check(
            proofs.keys() == {"reference"}
            and "draft_bytes" not in data
            and "layout" not in data,
            "Wrong native path",
        )
        control = proofs["reference"]
    else:
        placement(data["layout"], cap)
        control = ref["proof"]["reference"]
        ev.check(
            data["sources"] == ref["sources"]
            and data["build"] == ref["build"]
            and data["draft_bytes"] == 581592576
            and proofs == {"mtp": control, "mixer": control},
            "Changed code, logits, responses or caches",
        )
    proof(control, cap)
    samples(data["runs"], cap, control, native)


def summarize(cap, native, joined):
    for task in text.rows(cap):
        ctrl = native["proof"]["reference"][task]
        baseline = None
        for mode, data in (("reference", native), ("mtp", joined), ("mixer", joined)):
            runs = [r["samples"][task] for r in data["runs"] if r["method"] == mode]
            tokens = ctrl["tokens"]
            speed = median(dash.rate(r) for r in runs)
            wall = 1e9 * tokens * len(runs) / sum(r["total_ns"] for r in runs)
            if mode == "mtp":
                baseline = (speed, wall)
            ledger = runs[0]["events"]
            yield {
                "capacity": cap,
                "task": task,
                "prompt": text.LENGTH[cap],
                "output": tokens,
                "eos": ctrl["eos"],
                "method": mode,
                "samples": len(runs),
                "decode_median": speed,
                "first_run": dash.rate(runs[0]),
                "last_run": dash.rate(runs[-1]),
                "ttft_ms": median(r["first_ns"] for r in runs) / 1e6,
                "wall_tok_s": wall,
                "decode_vs_mtp": speed / baseline[0] if baseline else None,
                "wall_vs_mtp": wall / baseline[1] if baseline else None,
                "blocks": len(ledger),
                "accepted": sum(row[2] for row in ledger),
                "copied": sum(row[3] for row in ledger),
                **{f"blocks_{w}": sum(row[1] + 1 == w for row in ledger) for w in WIDE},
                "peak_bytes": data["peak"],
            }


def report(folder, records, *, git, write, caps):
    base = ev.read(records / "reference.json")
    ev.validate(base, base)
    results = []
    for cap in caps:
        ref = ev.read(folder / f"{cap}-reference.json")
        joint = ev.read(folder / f"{cap}-mixer.json")
        verify(ref, base, None, cap, git=git)
        verify(joint, base, ref, cap, git=git)
        results.extend(summarize(cap, ref, joint))
    if tuple(caps) == tuple(text.LENGTH):
        out = io.StringIO()
        w = csv.DictWriter(out, fieldnames=results[0], lineterminator="\n")
        w.writeheader()
        w.writerows(results)
        path = folder / "summary.csv"
        if write:
            path.write_text(out.getvalue())
        ev.check(path.read_bytes() == out.getvalue().encode(), "Stale ranked results")
    for s in results:
        print(
            s["capacity"],
            s["task"],
            s["method"],
            s["output"],
            round(s["decode_median"], 2),
            round(s["wall_tok_s"], 2),
            s["blocks_128"],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", nargs="?", type=Path, default=OUT)
    p.add_argument("--records", type=Path, default=ev.OUT)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    p.add_argument("--capacity", choices=text.LENGTH, type=int)
    a = p.parse_args()
    report(
        a.folder,
        a.records,
        git=a.git,
        write=a.write,
        caps=[a.capacity] if a.capacity else tuple(text.LENGTH),
    )
