"""Recompute draft choices and the predeclared MTP7 speed test, offline."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import evidence as ev
import retrieval_check
import search_check
import short_mixer_check as common

OUT = ev.OUT.parent / "draft-threshold"
REV = "6182f1c46f1ca634fdeec2d9215c1c769fafea42"
PROBE = "a9743fa2e39bddb78a34947cd72a8877cce63d46e1ecc3dc75dbaee97d317de1"
CUTS = {
    "A": [0.45, 0.75],
    "B": [0.55, 0.85],
    "C": [0.33, 0.60],
    "D": [0.21, 0.45],
    "E": [0.12, 0.30],
    "F": [0.07, 0.20],
}
ORDER = tuple(CUTS) + tuple(reversed(CUTS))


def events(trace, key):
    """Replay decisions from the cumulative shortlist scores, including the last budget."""
    scores = trace["probability"]
    kept, extend = CUTS[key]
    cursor = 0
    room = 127
    rows = trace["blocks"]
    for computed, checked, accepted in rows:
        limit = min(7, room - 1)
        ev.check(
            all(type(v) is int for v in (computed, checked, accepted))
            and 1 <= checked <= computed <= limit
            and 0 <= accepted <= checked,
            "Impossible block",
        )
        span = scores[cursor : cursor + computed]
        ev.check(
            len(span) == computed
            and all(type(x) is float and 0.0 <= x <= 1.0 for x in span)
            and all(a >= b for a, b in itertools.pairwise(span))
            and all(x >= extend for x in span[:-1])
            and (computed == limit or span[-1] < extend),
            "Inconsistent cumulative scores or early stop",
        )
        want = computed - 1 if span[-1] < kept and computed > 1 else computed
        ev.check(checked == want, "Different keep decision")
        room -= accepted + 1
        cursor += computed
    ev.check(cursor == len(scores) and room in (0, 1), "Incomplete draft history")
    return [len(rows), cursor, sum(v[1] for v in rows), sum(v[2] for v in rows), room]


def eligible(speed, changes):
    return speed >= 1 and min(changes) > 0


def policy(rows):
    """Largest aggregate decode gain that meets both restrictions."""
    choices = [
        a
        for a in CUTS
        if a != "A" and eligible(rows[a]["gain_pct"], rows[a]["order_pct"])
    ]
    return max(choices, key=lambda a: rows[a]["gain_pct"], default=None)


def summarize(d, baseline):
    ev.check(
        d["policies"] == CUTS and d["events"].keys() == CUTS.keys(), "Wrong cutoffs"
    )
    result = {}
    for key, trace in d["events"].items():
        ev.check(trace.keys() == common.CASES.keys(), "Missing input")
        counts = []
        for name in common.CASES:
            counts.append(events(trace[name], key))
        totals = map(sum, zip(*counts, strict=True))
        fields = ("blocks", "computed", "checked", "accepted", "tails")
        result[key] = dict(zip(fields, totals, strict=True))
        if key == "A":
            ev.check(
                ev.fingerprint({k: r["blocks"] for k, r in trace.items()})
                == baseline["schedule"],
                "Changed A schedule",
            )
    ordered = {key: [] for key in CUTS}
    for i, (step, arm) in enumerate(zip(d["timed"], ORDER, strict=True)):
        ev.check(step["arm"] == arm, "Wrong timing order")
        rows = step["rows"]
        cases = list(common.CASES)
        if i >= len(CUTS):
            cases.reverse()
        for row, name in zip(rows, cases, strict=True):
            ev.check(row["case"] == name, "Wrong prompt order")
            common.clock(row, d["proof"][name])
        ordered[arm].append(rows)
    for key, pairs in ordered.items():
        a, b = pairs
        result[key]["pooled"] = common.rates(a + b)
        result[key]["times"] = [common.rates(a), common.rates(b)]
        result[key]["order_pct"] = [
            common.compare(base, sample)["decode_tok_s"]
            for base, sample in zip(
                result["A"]["times"], result[key]["times"], strict=True
            )
        ]
        result[key]["gain_pct"] = common.compare(
            result["A"]["pooled"], result[key]["pooled"]
        )["decode_tok_s"]
    return {"cases": result, "selected": policy(result)}


def audit(d, refs, prior, git):
    ref, ctrl, _, sha = refs
    retrieval_check.provenance(d, ref, common.SOURCES, git, builds=search_check.BUILDS)
    script = Path(__file__).with_name("threshold_probe.py")
    ev.check(
        d["script"] == PROBE == hashlib.sha256(script.read_bytes()).hexdigest()
        and d["profile"] == prior["profile"] == "channel4"
        and d["settings"] == common.source.settings("channel4", "rust")
        and d["control"] == prior["control"] == ev.fingerprint(ctrl)
        and d["cache"] == prior["cache"] == sha
        and all(info["kernel"]["commit"] == REV for info in d["build"].values()),
        "Changed draft, package, control or profile",
    )
    ev.check(
        d["proof"] == prior["proof"] and d["proof"].keys() == common.CASES.keys(),
        "Changed fixed reference",
    )
    for name, n in common.CASES.items():
        common.proof(d["proof"][name], n)
    return summarize(d, prior)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    common.source.q.args(p)
    p.add_argument("folder", type=Path, nargs="?", default=OUT)
    p.add_argument("--write", action="store_true")
    p.add_argument("--git", action="store_true")
    a = p.parse_args()
    d = ev.read(a.folder / "channel4.json")
    prior = ev.read(a.panel.parent / "short-mixer/channel4.json")
    data = audit(d, common.source.references(a, "channel4"), prior, a.git)
    raw = json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n"
    path = a.folder / "summary.json"
    if a.write:
        path.write_text(raw)
    ev.check(raw == path.read_text(), "Changed summary")
    for key, row in data["cases"].items():
        print(key, row["blocks"], round(row["gain_pct"], 3), row["order_pct"])
    print("selected", data["selected"])


if __name__ == "__main__":
    main()
