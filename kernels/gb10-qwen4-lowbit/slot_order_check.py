"""Audit two slot orders, repeated twice, and concurrent proofs of a public GB10 probe."""

import argparse
from pathlib import Path

import cohort_check as cohorts
import evidence as ev
import retrieval_check
import search_check
import spark_profile_check as spark

BASE = ev.OUT.parent / "slot-order"
SOURCE = cohorts.SOURCE | {"slot_order_run.py", "slot_order_check.py"}
PEER = "69259bac2bb7172f80522031b2421f11eec1cd3e"
TOKENIZER = "acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e"
REQUESTS = {
    "numbers": (21, "308eb439c81d3d8771845a4d8dd24766d93dda7f5aa3837a0a5fcfbdb70f2f94"),
    "days": (10, "dee57e170caa796f3fbe4d4f89640bdc8b4a6c4f0cc250407d5a9c9a33219016"),
}
N = 320
WATCH = (218, 229, 283, 294, 320)
NATIVE, DENSE, W3 = PROFILES = cohorts.base.PROFILES


def config(profile):
    ev.check(profile in PROFILES, "Unknown profile")
    cfg = {
        "greedy": True,
        "sample_seed": 42,
        "ignore_eos": True,
        "mask_eos": False,
        "tokens": N,
        "tokenizer": TOKENIZER,
        "peer": PEER,
        "inputs": {k: sha for k, (_, sha) in REQUESTS.items()},
    }
    if profile != NATIVE:
        spec = cohorts.setup(profile, 4, True, False)
        cfg.update(
            {
                "capacity": spec["capacity"],
                # Four-bit screening is valid only with an active head.
                # Full logits need the decoder's neutral screening defaults.
                "settings": spec["settings"] | {"screen_head": False, "screen_bits": 5},
                "bits": spec["bits"],
                "depth": spec["deep"],
                "shared_routes": True,
                "shared_qo": True,
                "bf16_tiles": profile == DENSE,
            }
        )
    return cfg


def orders(width):
    ev.check(width in (2, 4), "Unexpected concurrency")
    a, b = REQUESTS
    first = [a, b] if width == 2 else [a, b, b, a]
    other = [b, a] if width == 2 else [b, a, a, b]
    return [first, other, other, first]


def proof(item, key):
    return check_proof(item, key, REQUESTS, N, WATCH)


def check_proof(item, key, requests, limit, watch):
    n, digest = requests[key]
    ev.check(
        item["input"] == digest
        and item["shape"] == [limit, ev.V]
        and item["tokens"] == limit
        and item["logits"] == item["scores"],
        "Missing raw scores",
    )
    for field in ("output", "text", "logits"):
        ev.sha(item[field])
    endings = item["eos"]
    ev.check(
        isinstance(endings, list)
        and all(type(x) is int and 1 <= x <= limit for x in endings)
        and endings == sorted(set(endings)),
        "Unexpected EOS position",
    )
    ev.check(set(item["watch"]) == {str(n) for n in watch}, "Missing watched position")
    for obs in item["watch"].values():
        ev.sha(obs["logits"])
        ev.sha(obs["token"])
        ev.check(
            type(obs["gap"]) is float and ev.finite(obs["gap"]) and obs["gap"] >= 0,
            "Invalid top-two margin",
        )
    return ev.cache_size(item["cache"], n + limit - 1)


def schedule(rows):
    return check_commits(rows, N, 4, 8)


def check_commits(rows, limit, slots, maximum):
    ev.check(
        isinstance(rows, list) and 1 <= len(rows) < limit,
        "Unexpected number of replays",
    )
    taken = [1] * slots
    histories = [[] for _ in taken]
    for step in rows:
        ev.check(
            isinstance(step, str)
            and len(step) == slots
            and step.isascii()
            and step.isdigit()
            and min(taken) < limit,
            "Bad schedule",
        )
        for j, ch in enumerate(step):
            n = int(ch)
            ev.check(
                (n > 0) == (taken[j] < limit) and n <= min(maximum, limit - taken[j]),
                "Invalid live or inactive slot",
            )
            if n:
                histories[j].append(n)
                taken[j] += n
    ev.check(min(taken) == limit, "Truncated request")
    return histories


def compare(orders_data, width, control):
    plan = orders(width)
    ev.check(
        isinstance(orders_data, list) and len(orders_data) == len(plan),
        "Incomplete ABBA",
    )
    per_key = {k: [] for k in REQUESTS}
    replay = []
    for row, expected in zip(orders_data, plan, strict=True):
        ev.check(
            row["slots"] == expected and len(row["proofs"]) == width,
            "Changed physical slot assignment",
        )
        if width == 4:
            h = schedule(row["commits"])
            replay.append(max(map(len, h)))
        else:
            ev.check("commits" not in row and row["steps"] == N, "Wrong direct steps")
            h = [[1] * (N - 1)] * width
            replay.append(N - 1)
        for j, (key, item) in enumerate(zip(expected, row["proofs"], strict=True)):
            proof(item, key)
            ev.check(
                ev.fingerprint(item) == ev.fingerprint(control[key]),
                f"Changed IDs, logits or cache for {key} at slot {j}",
            )
            per_key[key].append(h[j])
    return {
        "requests": len(plan) * width,
        "replays": replay,
        "paths": {
            k: {
                "distinct": len({tuple(p) for p in paths}),
                "steps": [len(p) for p in paths],
            }
            for k, paths in per_key.items()
        },
    }


def audit(d, profile, inputs, *, git):
    anchor = spark.gold(inputs, "w3-shared")
    retrieval_check.provenance(d, anchor, SOURCE, git, builds=search_check.BUILDS)
    ev.check(
        d["profile"] == profile
        and d["config"] == config(profile)
        and d["weights"] == (anchor["source"] if profile == W3 else ev.REVISION)
        and len({x["kernel"]["commit"] for x in d["build"].values()}) == 1
        and type(d["peak"]) is int
        and 0 < d["peak"] < 95 << 30,
        "Incompatible model, build or workload",
    )
    control = d["serial"]
    ev.check(set(control) == set(REQUESTS), "Missing control")
    count = sum(proof(control[k], k) for k in REQUESTS)
    result = {
        "cache": count,
        "tokens": len(control) * N,
        "logits": len(control) * N * ev.V,
        "serial": ev.fingerprint(control),
    }
    if profile == NATIVE:
        ev.check("runs" not in d and "graph" not in d, "Separate reference required")
        return result
    cohorts.capture(d["graph"], profile, 4, "deep")
    ev.check(set(d["runs"]) == {"2", "4"}, "Missing width")
    rows = {str(w): compare(d["runs"][str(w)], w, control) for w in (2, 4)}
    total = sum(r["requests"] for r in rows.values())
    return result | {
        "widths": rows,
        "checked": total,
        "rows": total * N,
        "elements": total * N * ev.V,
        "cache_elements": total // 2 * count,
    }


def summarize(folder, inputs, git):
    data = {name: ev.read(folder / (name + ".json")) for name in PROFILES}
    ev.check(
        len({ev.fingerprint([v["sources"], v["build"]]) for v in data.values()}) == 1,
        "Different source or build",
    )
    details = {
        profile: audit(d, profile, inputs, git=git) for profile, d in data.items()
    }
    ev.check(
        details[DENSE]["serial"] == details[NATIVE]["serial"],
        "BF16 control differs from Transformers",
    )
    return {
        "profiles": details,
        "revision": data[NATIVE]["build"][ev.HERE.name]["kernel"]["commit"],
    }


def main():
    import json

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", nargs="?", type=Path, default=BASE)
    p.add_argument("--inputs", type=Path, default=BASE.parent)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    obj = summarize(a.folder, a.inputs, a.git)
    target = a.folder / "summary.json"
    if a.write:
        target.write_text(json.dumps(obj, indent=2) + "\n")
    ev.check(
        ev.fingerprint(ev.read(target)) == ev.fingerprint(obj), "Stale schedule report"
    )
    print(
        "Matched serial and concurrent outputs, logits and live caches", obj["revision"]
    )


if __name__ == "__main__":
    main()
