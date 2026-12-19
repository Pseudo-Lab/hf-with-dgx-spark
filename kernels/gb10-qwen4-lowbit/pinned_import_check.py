"""Audit paired imports and the full generation on the pinned CPU scratch path."""

import argparse
import json
from statistics import median

import evidence as ev
import expert_pages_check as pages
import expert_restore_check as restore

OUT = ev.OUT.parent / "pinned-import"


def gains(runs):
    out = {}
    for mode in ("C", "D"):
        # Pair first and second visits separately within the same matrix.
        pairs = {}
        for i, j, step in runs:
            if step["path"].upper() != mode:
                continue
            key = (i, j // 4)
            times = pairs.setdefault(key, {})
            ev.check(
                step["path"] not in times
                and type(step["total_ns"]) is int
                and step["total_ns"] > 0,
                "Duplicate mode or invalid time",
            )
            times[step["path"]] = step["total_ns"]
        ev.check(
            set(pairs) == {(i, j) for i in range(80) for j in (0, 1)}
            and all(set(t) == {mode, mode.lower()} for t in pairs.values()),
            "Incomplete pairs",
        )
        times = [(t[mode], t[mode.lower()]) for t in pairs.values()]
        a, b = (sum(t[k] for t in times) for k in (0, 1))
        out[mode] = {
            "wins": sum(y < x for x, y in times),
            "same_time": sum(y == x for x, y in times),
            "pairs": len(times),
            "speedup": a / b,
            "saved_fraction": 1 - b / a,
            "median_saved_fraction": median(1 - y / x for x, y in times),
        }
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    restore.args(p)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    p.set_defaults(folder=OUT)
    a = p.parse_args()
    d = ev.read(a.folder / "imports.json")
    runs = pages.imports(d, a, paired=True)
    refs, reference = restore.references(a)
    post = ev.read(a.folder / "5.json")
    proof = restore.validate(post, 5, refs, reference, a.git, host=True, pinned=True)
    ev.check(d["build"] == proof["build"], "Different import and generation builds")
    # The graph probes and tensor-level cache hashes come from an independent run.
    prior = ev.read(OUT.parent / "host-grams" / "5.json")
    control = restore.validate(prior, 5, refs, reference, a.git, host=True)
    for k in ("experts", "grams", "cache", "proof", "probes"):
        ev.check(proof[k] == control[k], "Different " + k)
    data = {
        "matrices": pages.matrix_summary(runs, pages.PAIRED),
        "comparisons": gains(runs),
        "verified": [x["verified"] for x in (d, post, prior)],
        "pinned_reads_full": sum(post["pinned_reads"]),
        "pinned_reads_imports": sum(r["pinned_reads"] for _, _, r in runs),
    }
    path = a.folder / "summary.json"
    raw = json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n"
    if a.write:
        path.write_text(raw)
    ev.check(path.read_text() == raw, "Different pinned import summary")
    print(
        len(runs),
        "imports plus full model with",
        data["pinned_reads_full"],
        "pinned segments checked",
    )
    for mode, pair in data["comparisons"].items():
        print(mode, pair["wins"], "/", pair["pairs"], "faster", pair["speedup"])


if __name__ == "__main__":
    main()
