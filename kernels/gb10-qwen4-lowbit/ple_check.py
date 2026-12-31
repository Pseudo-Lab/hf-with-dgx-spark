"""Check the paired PLE experiment against the prior 128-row mixer experiment."""

import argparse
import csv
import io
from pathlib import Path
from statistics import median

import dash_check as dash
import dash_inputs as spec
import evidence as ev
import retrieval_check
import search_check

ARMS = ("serial", "ple")
ORDER = tuple(ARMS[int(s == "B")] for s in "ABBABAAB" * 2)
WIDTHS = (*range(1, 9), 16, 32, 64, 128)
SOURCES = dash.SOURCES | {
    "ple_run.py",
    "ple_check.py",
    "ranked_panel_run.py",
    "ranked_suffix_run.py",
    "ranked_panel_check.py",
    "ranked_suffix_check.py",
    "ranked_inputs.py",
}


def histories(calls, arm):
    # Two dry runs and one capture per width. A linked graph contains
    # one independent 16-position lexical pass for every slab.
    ev.check(arm in ARMS, "Invalid arm")
    passes = 3 * sum(max(1, w // 16) for w in WIDTHS)
    expected = ["ple_grams", "ple_residual"] * passes if arm == "ple" else []
    ev.check(calls == expected, "Unexpected lexical kernel capture")


def prior(folder, records, git):
    base = ev.read(records / "reference.json")
    ref = ev.read(folder / "reference.json")
    mixer = ev.read(folder / "mixer.json")
    dash.audit(ref, base, None, git=git)
    dash.audit(mixer, base, ref, git=git)
    ev.check(mixer["mode"] == "mixer", "Expected prior mixer")
    return base, mixer


def clocks(row, baseline):
    # Preserve even the distribution of accepted proposals and the number
    # of exact vocabulary rows rescored. Exclude only three clock fields.
    keys = ("first_ns", "last_ns", "total_ns")
    f, last, total = (row[k] for k in keys)
    ev.check(
        all(type(v) is int for v in (f, last, total)) and 0 < f < last <= total,
        "Wrong timing",
    )
    ev.check(
        ev.fingerprint({**baseline, **{k: row[k] for k in keys}})
        == ev.fingerprint(row),
        "Changed output, cache or proposal path",
    )


def pairs(rows, arms=ARMS):
    result = []
    for i in range(0, len(rows), 2):
        both = {q["method"]: q["samples"] for q in rows[i : i + 2]}
        ev.check(both.keys() == set(arms), "Missing matched run")
        result.append(both)
    return result


def timing(runs, arms=ARMS, order=ORDER):
    ev.check(tuple(x["method"] for x in runs) == order, "Expected two ABBA BAAB cycles")
    matched = pairs(runs, arms)
    results = []
    for task in spec.LIMITS:
        columns = {m: [group[m][task] for group in matched] for m in arms}
        old, new = (columns[m] for m in arms)
        gain = [dash.rate(q) / dash.rate(p) for p, q in zip(old, new, strict=True)]
        rates = [median(map(dash.rate, col)) for col in (old, new)]
        wall = [
            sum(y["tokens"] for y in col) * 1.0e9 / sum(y["total_ns"] for y in col)
            for col in (old, new)
        ]
        first = [median(y["first_ns"] for y in col) / 1.0e6 for col in (old, new)]
        results.append(
            {
                "task": task,
                "tokens": old[0]["tokens"],
                "pairs": len(matched),
                f"{arms[0]}_decode": rates[0],
                f"{arms[1]}_decode": rates[1],
                "decode_ratio": rates[1] / rates[0],
                f"{arms[0]}_total": wall[0],
                f"{arms[1]}_total": wall[1],
                "total_ratio": wall[1] / wall[0],
                f"{arms[0]}_first_ms": first[0],
                f"{arms[1]}_first_ms": first[1],
                "gain_min": min(gain),
                "gain_median": median(gain),
                "gain_max": max(gain),
                "improved": sum(g > 1 for g in gain),
            }
        )
    return results


def probe(n, record):
    from math import isfinite

    hashes = []
    for field in ("hashes", "mutated"):
        p = record[field]
        ev.check(
            p.keys() == set(ARMS) and p["serial"] == p["ple"],
            "Different lexical history",
        )
        ev.sha(p["serial"])
        hashes.append(p["serial"])
    ev.check(hashes[0] != hashes[1], "Stale PLE graph")
    runs = record["times_us"]
    ev.check(
        [arm for arm, _ in runs] == list(ARMS + ARMS[::-1]) * 10
        and all(type(t) is float and t > 0 and isfinite(t) for _, t in runs),
        "Expected 20 alternating PLE pairs",
    )
    old, new = [median(t for label, t in runs if label == arm) for arm in ARMS]
    return {"width": n, "serial_us": old, "ple_us": new, "ratio": old / new}


def audit(data, control, prior_run, git):
    retrieval_check.provenance(data, control, SOURCES, git, builds=search_check.BUILDS)
    ev.check(
        len({b["kernel"]["commit"] for b in data["build"].values()}) == 1
        and data["reference"] == prior_run["verified"]
        and data["prompts"] == prior_run["prompts"]
        and data["draft_bytes"] == prior_run["draft_bytes"]
        and data["traces"] == prior_run["traces"]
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
                data[field][mode] == prior_run[field]["mixer"],
                "Changed control tokens, logits or cache",
            )
    control_row = next(r for r in prior_run["runs"] if r["method"] == "mixer")
    for run in data["runs"]:
        ev.check(
            run["rust_ple"] is (run["method"] == "ple")
            and all(
                run[k] == control_row[k]
                for k in ("expert_tiles", "attn_tiles", "rust_mixer")
            )
            and run["samples"].keys() == spec.LIMITS.keys(),
            "Changed PLE or mixer geometry",
        )
        for task, row in run["samples"].items():
            clocks(row, control_row["samples"][task])
    ev.check(data["probe"].keys() == {str(n) for n in WIDTHS[:9]}, "Missing PLE width")
    isolated = [probe(n, data["probe"][str(n)]) for n in WIDTHS[:9]]
    return timing(data["runs"]), isolated


def report(folder, records, git, write):
    rows, isolated = audit(
        ev.read(folder / "ple.json"), *prior(folder, records, git), git
    )
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    path = folder / "ple.csv"
    if write:
        path.write_text(buf.getvalue())
    ev.check(path.read_bytes() == buf.getvalue().encode(), "Stale PLE report")
    blocks = io.StringIO()
    writer = csv.DictWriter(blocks, fieldnames=list(isolated[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(isolated)
    path = folder / "ple-block.csv"
    if write:
        path.write_text(blocks.getvalue())
    ev.check(
        path.read_bytes() == blocks.getvalue().encode(),
        "Stale isolated PLE measurements",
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
