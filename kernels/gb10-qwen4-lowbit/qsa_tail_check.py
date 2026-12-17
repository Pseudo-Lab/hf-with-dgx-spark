"""Verify full-model BF16 prompt edits and isolate matched QSA suffixes."""

import argparse
import json
from collections import Counter
from pathlib import Path

import compact_delta_check as store
import delta_scan_check as scan
import evidence as ev
import long_answers_check as long
import retrieval_check
import search_check

PROFILE = "lossless-plus"
OUT = ev.OUT.parent / "qsa-tail"
SOURCES = (
    long.SOURCES
    | store.SOURCES
    | {"qsa_tail_run.py", "qsa_tail_check.py", "prefix_session.py"}
)
LIMIT = store.BUDGET[PROFILE]
KEYS = store.FAMILIES
PROMPTS = store.CASES[:-1]
ORDER = "TABBAT"
LAYERS = ("3", "39")
MICRO = "ABBABAAB" * 2
SETTINGS = {
    "mode": "mixer",
    "rust_pack": True,
    "mapped_grams": True,
    "dense": "extended",
    "capacity": 32768,
}


def variant(span):
    return ("attend_short_tail", 16) if span <= 256 else ("attend_sparse_tail", 32)


def cases(i):
    return PROMPTS if i < len(ORDER) // 2 else ("anchor", *reversed(PROMPTS[1:]))


def spans(n):
    return (128, 512, 2048, n - 128)


def operator(n, row):
    ev.sha(row["sdpa"])
    ev.check(set(row["operands"]) == {"q", "k", "v", "bits"}, "Missing packed inputs")
    for digest in row["operands"].values():
        ev.sha(digest)
    ev.check(
        row["elements"] == n * 4096
        and row["order"] == MICRO
        and list(row["timings"]) == list(map(str, spans(n))),
        "Missing suffix checks",
    )
    result = {}
    for span in spans(n):
        name, width = variant(span)
        item = row["timings"][str(span)]
        ev.check(
            item["kernel"] == name
            and item["width"] == width
            and item["exact"] == {"A": row["sdpa"], "B": row["sdpa"]},
            "Different suffix or overwritten prefix",
        )
        result[str(span)] = scan.pairs(item["ms"], MICRO, 1)
    return result


def calls(arm, row):
    qsa = Counter()
    if arm == "T":
        ev.check(
            not row["qsa"] and not row["delta"] and row["scans"] == 30,
            "Expected a fresh prefill",
        )
        qsa["attend_sparse"] = 10
    else:
        for hit in row["qsa"]:
            start, n = hit["rows"], hit["tokens"]
            if not start:
                qsa["attend_sparse"] += 1
            elif arm == "B" and start < n:
                target, _ = variant((n + 127) // 128 * 128 - start)
                qsa[target] += 1
    ev.check(
        row["calls"]
        == {
            "scan": {"delta_scan": row["scans"]},
            "qsa": dict(qsa),
            "fusion": {"fused_delta_prepare": row["scans"]},
            "join": {"residual_norm": 79, "consumed": 79},
        },
        "Different full, tail or fused dispatch",
    )


def stats(rows):
    table = {}
    for key in ("all", "revisions", *PROMPTS):

        def include(case, key=key):
            return (
                key == "all" or (key == "revisions" and case != "anchor") or key == case
            )

        series = {}
        for metric in ("first_ns", "total_ns"):
            grouped = {k: [] for k in "TAB"}
            for step in rows:
                grouped[step["arm"]].append(
                    sum(r[metric] for r in step["records"] if include(r["case"]))
                )
            series[metric] = grouped
        table[key] = series
    return table


def family(data, expected, key):
    n = int(key.split("-")[0])
    ev.check(
        data["inputs"] == expected["inputs"]
        and ev.fingerprint(data["inputs"]) == store.prior.INPUTS[key],
        "Changed prompts",
    )
    target = {x["case"]: x["proof"] for x in expected["passes"][0]["records"]}
    layers = LAYERS if key in KEYS[:2] else ()
    ev.check(list(data["operators"]) == list(layers), "Different QSA layers")
    ops = {k: operator(n, row) for k, row in data["operators"].items()}
    seen = {}
    bank = None
    suffixes = Counter()
    for i, (step, arm) in enumerate(zip(data["passes"], ORDER, strict=True)):
        ev.check(step["arm"] == arm, "Different timing order")
        saved = step["inventory"]
        if arm == "T":
            ev.check(saved == [], "Unexpected retained bank")
        elif bank is None:
            bank = saved
        else:
            ev.check(bank == saved, "Different prefix storage")
        for case, row in zip(cases(i), step["records"], strict=True):
            store.prior.timing(row, case, "A" if arm == "T" else "B", n)
            store.prior.proof(row["proof"], n - 7 if case == "shorter" else n)
            ev.check(
                row["proof"] == target[case],
                "Different full logits, scores, IDs or cache",
            )
            ev.check(
                all(type(t) is int and t >= 0 for t in row["gc2_ns"]),
                "Invalid GC duration",
            )
            minimum = row["minimum"]
            ev.check(
                type(minimum) is int
                and 1 <= minimum <= 8
                and minimum == seen.setdefault("minimum", minimum),
                "Different minimum proposal block",
            )
            remaining = store.prior.STEPS - 1
            for draft, choice in zip(row["checked"], row["accepted"], strict=True):
                ev.check(
                    type(choice) is type(draft) is int
                    and 0 <= choice <= draft <= 127
                    and minimum <= draft + 1 <= remaining,
                    "Impossible verification width",
                )
                remaining -= choice + 1
            ev.check(0 <= remaining < minimum, "Incomplete proposal trace")
            trace = row["checked"], row["accepted"]
            ev.check(
                trace == seen.setdefault(case, trace),
                "Changed proposal or acceptance lengths",
            )
            if arm != "T":
                store.counters(row, "B", n, PROFILE, case, saved)
                hit = row["qsa"], row["delta"], row["reuse"]
                ev.check(
                    hit == seen.setdefault(("reuse", case), hit),
                    "Different reusable rows",
                )
                if arm == "B":
                    for x in row["qsa"]:
                        if 0 < x["rows"] < x["tokens"]:
                            suffixes[n - x["rows"]] += 1
            calls(arm, row)
    ev.check(suffixes[128] > 0, "Missing narrow tails")
    return {
        "series": stats(data["passes"]),
        "operators": ops,
        "suffixes": dict(sorted(suffixes.items())),
        "layers": len(bank),
        "peak": {
            k: max(
                r["peak"]
                for step in data["passes"]
                if step["arm"] == k
                for r in step["records"]
            )
            for k in "TAB"
        },
    }


def audit(d, refs, ctrl, git):
    retrieval_check.provenance(d, refs[0], SOURCES, git, builds=search_check.BUILDS)
    long.placement(d["layout"])
    ev.check(
        d["traces"] == ev.fingerprint(refs[0]["traces"])
        and d["settings"] == SETTINGS
        and d["experts"] == ev.fingerprint(ctrl)
        and d["budget"] == LIMIT
        and d["profile"] == PROFILE
        and d["steps"] == store.prior.STEPS
        and d["corpus"] == store.prior.CORPUS
        and d["draft_bytes"] > 0
        and list(d["families"]) == list(KEYS)
        and len({b["kernel"]["commit"] for b in d["build"].values()}) == 1,
        "Unexpected model or kernel build",
    )
    return {k: family(v, ctrl["families"][k], k) for k, v in d["families"].items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    store.args(p)
    p.add_argument("folder", type=Path, nargs="?", default=OUT)
    p.add_argument("--write", action="store_true")
    p.add_argument("--git", action="store_true")
    a = p.parse_args()
    d = ev.read(a.folder / (PROFILE + ".json"))
    data = audit(d, *store.references(a, PROFILE), a.git)
    dest = a.folder / "summary.json"
    raw = json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if a.write:
        dest.write_text(raw)
    ev.check(dest.read_text() == raw, "Stale tail report")
    for key, v in data.items():
        print(key, v["series"]["all"]["total_ns"], v["suffixes"])


if __name__ == "__main__":
    main()
