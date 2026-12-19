"""Compare staged Qwen4 starts and verify every expert and n-gram shard offline."""

import argparse
import json
from statistics import median

import evidence as ev
import expert_pages_check as pages
import expert_restore_check as restore

OUT = ev.OUT.parent / "host-grams"


def timing(folder, refs, git, expected):
    rows = []
    sources = []
    for i in range(len(pages.ORDER)):
        d = ev.read(folder / f"{i}.json")
        ev.check(
            d["gram_transport"] == "cpu-host-node" and d["build"] == expected,
            "Different transport or packages",
        )
        rows.append(pages.audit(d, i, refs, git))
        sources.append(d["verified"])
    fields = pages.starts(rows)
    requests = {}
    for key in pages.model.KEYS:
        for kind in ("first", "repeat"):
            name = f"{kind}_{key}"
            ttft = [row[name + "_ttft_s"] for row in rows]
            total = [row[name + "_total_s"] for row in rows]
            steps = [t - f for t, f in zip(total, ttft, strict=True)]
            ev.check(all(x > 0 for x in steps), "Empty decode")
            requests[name] = {
                "median_first_s": median(ttft),
                "median_total_s": median(total),
                "median_remaining_s": median(steps),
            }
    return {
        "run_hashes": sources,
        "starts": fields,
        "requests": requests,
        "samples": len(rows) * len(requests),
        "min_available_gib": min(r["min_available_gib"] for r in rows),
        "peak_gib": max(r["peak_gib"] for r in rows),
    }


def report(a):
    refs, reference = restore.references(a)
    results = [
        restore.validate(
            ev.read(a.folder / f"{i}.json"), i, refs, reference, a.git, host=True
        )
        for i in restore.SLOTS
    ]
    truth = results[0]
    ev.check(all(x == truth for x in results), "Different full table or generation")
    return {
        "order": pages.ORDER,
        "starts_checked": list(restore.SLOTS),
        "expert_words_per_start": pages.TOTAL // 2,
        "rows_per_start": 128 * restore.HEIGHT,
        "probe_rows_per_mode_per_start": 128 * restore.PROBES,
        "n_gram_table": ev.fingerprint(truth["grams"]),
        "probes": ev.fingerprint(truth["probes"]),
        "experts": ev.fingerprint(truth["experts"]),
        **timing(a.folder / "timing", refs, a.git, truth["build"]),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    restore.args(p)
    p.set_defaults(folder=OUT)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    data = report(a)
    raw = json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n"
    path = a.folder / "summary.json"
    if a.write:
        path.write_text(raw)
    ev.check(path.read_text() == raw, "Changed CPU staging summary")
    print(
        data["samples"],
        "requests with staged n-grams and",
        len(restore.SLOTS),
        "separate table audits",
    )


if __name__ == "__main__":
    main()
