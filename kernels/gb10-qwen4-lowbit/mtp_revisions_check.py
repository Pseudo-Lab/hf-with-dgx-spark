"""Compare the two MTP checkpoint revisions while keeping the W3 target frozen."""

import argparse
import json
from pathlib import Path
from statistics import median

import adaptive_window_check as w
import basalt_weights as weights
import evidence as ev
import retrieval_check
import search_check

OUT = w.OUT.parent / "mtp-revisions"
SOURCES = w.SOURCES | {
    "basalt_weights.py",
    "mtp_revisions_check.py",
    "mtp_revisions_run.py",
}
CONFIG = "14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba"
REVS = (weights.PUBLIC, weights.LOCAL)
ORDER = REVS + REVS[::-1]
MODE = "gate16"


def policy(band):
    return w.policy(band, mixer=True) | {"order": list(ORDER), "limits": {MODE: 16}}


def hashes(meta):
    ev.check(
        weights.audit(meta) == {"text": 0, "vision": 0, "mtp": 31},
        "Different tensor families",
    )
    return {
        rev: {fname: meta["files"][rev][fname] for fname in weights.FILES[-3:]}
        | {weights.INDEX: weights.INDEX_SHA, "config.json": CONFIG}
        for rev in REVS
    }


def compare(rows, keys, proof, history):
    gold = dict(zip(keys, proof, strict=True))
    records = {k: {rev: [] for rev in REVS} for k in keys}
    previous = {rev: {} for rev in REVS}
    for j, (rev, arm) in enumerate(zip(ORDER, rows, strict=True)):
        ev.check(
            arm["revision"] == rev
            and arm["mode"] == MODE
            and arm["capture"] == w.capture(MODE)
            and arm["factor_bytes"] == 30 * 2 * 16 * 32 * 260 * 4,
            "Changed verifier",
        )
        for k, entry in zip(keys, arm["verified"], strict=True):
            ev.check(
                entry["index"] == k
                and entry["proof"] == ev.fingerprint(gold[k])
                and entry["attention"] == w.expected(k, MODE),
                "Wrong proof",
            )
            w.paths(entry["calls"], k, MODE)
        for k, row in zip(keys if j < 2 else keys[::-1], arm["runs"], strict=True):
            rate = w.sample(row, gold[k], k)
            events = (row["events"], row["series_blocks"])
            ev.check(
                row["attention"] == w.expected(k, MODE)
                and events == previous[rev].setdefault(k, events),
                "Changed acceptance schedule",
            )
            if rev == weights.LOCAL:
                ev.check(events == history[k], "Changed current MTP")
            records[k][rev].append(rate)
    result = []
    for i, by_rev in records.items():
        points = {}
        for rev, vals in by_rev.items():
            events, series = previous[rev][i]
            points[rev] = {
                "wall_s": median(v["wall_s"] for v in vals),
                "after_s": median(v["after_s"] for v in vals),
                "series": series,
                "blocks": len(events),
                **{
                    k: sum(e[j] for e in events)
                    for j, k in enumerate(["drafted", "checked", "accepted", "copied"])
                },
            }
        result.append(
            {
                "index": i,
                "tokens": gold[i]["tokens"],
                "times": points,
                "same_events": previous[weights.PUBLIC][i]
                == previous[weights.LOCAL][i],
                "pairs": [
                    w.ratios(left, right)
                    for left, right in zip(*by_rev.values(), strict=True)
                ],
            }
        )
    return result


def audit(d, a, band):
    control = w.anchor(a, band)
    ref, _, _ = w.staged.base.identity(a, w.staged.base.W3)
    retrieval_check.provenance(d, ref, SOURCES, a.git, builds=search_check.BUILDS)
    ev.check(
        all(
            d[k] == control[k]
            for k in ("target", "cache", "prompts", "capacity", "proof", "stock")
        )
        and d["anchor"] == control["verified"]
        and d["config"] == policy(band)
        and d["hashes"] == hashes(ev.read(a.revisions))
        and len({v["kernel"]["commit"] for v in d["build"].values()}) == 1
        and 0 < d["peak"] < 90 * 2**30,
        "Changed MTP setup",
    )
    prior = control["groups"]["1"]["rounds"][0]["runs"]
    history = {row["index"]: (row["events"], row["series_blocks"]) for row in prior}
    return {
        "verified": w.ctx.proofs(d["proof"], band, None),
        "results": compare(d["rounds"], tuple(w.ctx.BANDS[band]), d["proof"], history),
    }


def aggregate(rows):
    n = sum(r["tokens"] for r in rows)
    result = {}
    for rev in REVS:
        t = {
            k: sum(row["times"][rev][k] for row in rows) for k in rows[0]["times"][rev]
        }
        result[rev] = t | {
            "wall_tps": n / t["wall_s"],
            "decode_tps": (n - len(rows)) / t["after_s"],
            "fraction": t["accepted"] / t["checked"],
        }
    return result


def options(p):
    w.staged.options(p)
    p.add_argument("--control", type=Path, default=w.staged.OUT)
    p.add_argument("--revisions", type=Path, default=weights.ROOT / "revisions.json")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=OUT)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    options(p)
    a = p.parse_args()
    d = {
        band: audit(ev.read(a.folder / (band + ".json")), a, band)
        for band in ("short", "long")
    }
    d["all"] = aggregate(d["short"]["results"] + d["long"]["results"])
    print(d["all"])
    f = a.folder / "summary.json"
    if a.write:
        f.write_text(json.dumps(d, indent=2, allow_nan=False) + "\n")
    ev.check(d == ev.read(f), "MTP comparison changed")


if __name__ == "__main__":
    main()
