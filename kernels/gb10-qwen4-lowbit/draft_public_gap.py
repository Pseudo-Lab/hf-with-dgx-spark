"""Measure the decode rate gap on equal length, tag-matched public requests.

Compare delivered tokens per *reported* round and time per round. Neither
quantity identifies the speed of a particular kernel across runtimes.
"""

import argparse
import hashlib
import json
from pathlib import Path

import draft_public_check as draft
import evidence as ev
import public_panel as panel
import search_check

PEER = "74ac73e9715b13318911f4e2057fac10c9d263ad9036c43d4fd01bba6c8d32e0"


def summarize(rows):
    metrics = search_check.aggregate(rows)
    outputs = metrics["decode_tokens"]
    rounds = sum(x["rounds"] for x in rows)
    ev.check(
        len(rows) > 0
        and all(
            t["output_tokens"] == 512
            and t["stop"] == "length"
            and type(t["rounds"]) is int
            and type(t["matched"]) is int
            and 0 < t["rounds"] <= 511
            and t["matched"] >= 0
            and -1 <= t["rounds"] + t["matched"] - 511 <= 15
            for t in rows
        ),
        "Wrong budget or round counters",
    )
    return {
        "requests": len(rows),
        "rounds": rounds,
        "decode_tokens": outputs,
        "end_difference": sum(t["matched"] for t in rows) + rounds - outputs,
        "different_ends": sum(t["matched"] + t["rounds"] != 511 for t in rows),
        "tokens_per_round": outputs / rounds,
        "ms_per_round": 1000 * metrics["decode_s"] / rounds,
        "decode": metrics["decode_tok_s"],
        "all": metrics["e2e_tok_s"],
    }


def groups(data):
    return {
        "total": summarize(data),
        "questions": [
            {"kind": rows[0]["kind"], **summarize(rows)} for rows in panel.prompts(data)
        ],
    }


def peer(path, base):
    ev.check(hashlib.sha256(path.read_bytes()).hexdigest() == PEER, "Changed peer")
    d = ev.read(path)["public"]
    panel.matchup.compare_rows(base, d)
    ev.check(
        all(t["draft_n_accepted"] + t["rounds"] >= 511 for t in d["samples"]),
        "Unexpected peer counters",
    )
    return [{**r, "matched": r["draft_n_accepted"]} for r in d["samples"]]


def local(d, base):
    data = {k: [] for k in "ABC"}
    for key, trial in zip(draft.ORDER, d["runs"], strict=True):
        ev.check(trial["key"] == key, "Different run order")
        rows, _ = draft.rates(trial, base, d["proof"])
        for record, t in zip(rows["samples"], trial["timed"], strict=True):
            record.update(
                rounds=len(t["events"]), matched=sum(e[2] for e in t["events"])
            )
            ev.check(
                record["rounds"] + record["matched"] in (510, 511), "Wrong last step"
            )
            data[key].append(record)
    return data


def compare(x, y):
    a = summarize(x)
    b = summarize(y)
    speed = a["decode"] / b["decode"]
    count = a["tokens_per_round"] / b["tokens_per_round"]
    work = b["ms_per_round"] / a["ms_per_round"]
    ev.check(abs(count * work - speed) < 1e-12, "Wrong rate decomposition")
    return {
        **draft.by_prompt(x, y),
        "relative_tokens_per_round": count,
        "relative_rounds_per_second": work,
    }


def run(root):
    original = ev.read(root / "public-reference.json")
    panel.fingerprint(original)
    ev.check(original["verified"] == draft.STOCK, "Different reference")
    base = original["public"]
    path = root / "draft-public"
    d = ev.read(path / "channel4.json")
    panel.fingerprint(d)
    data = local(d, base)
    system = peer(root / "community" / "hibana-fast-12.json", base)
    results = {k: groups(v) for k, v in data.items()}
    results["hibana"] = groups(system)
    results["ratios"] = {k: compare(v, system) for k, v in data.items()}
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    p.add_argument("--folder", type=Path, default=panel.ROOT)
    a = p.parse_args()
    r = run(a.folder)
    f = a.folder / "draft-public" / "channel4-gap.json"
    payload = json.dumps(r, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if a.write:
        f.write_text(payload)
    ev.check(f.read_text() == payload, "Changed peer comparison")
    for key in ("A", "B", "C", "hibana"):
        print(key, r[key]["total"])
