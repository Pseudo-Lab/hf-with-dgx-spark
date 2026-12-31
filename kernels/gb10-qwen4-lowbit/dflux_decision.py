"""Estimate and test the value of one more DFlux position at every prefix."""

import argparse
import json
import statistics
import struct
from pathlib import Path

import dflux_check as duo
import evidence as ev
import retrieval_check
import search_check

SOURCE = duo.SOURCES | {"dflux_decision.py", "dflux_decision_run.py"}
OUT = duo.OUT.parent / "dflux-decision"
KS = (1, 2, 3, 5, 7)
PRICES = (8, 4, 6, 10, 12, 16, 20, 24, 32, 2, 1)
ORDER = "ABBA"


def width(probs, room, price):
    """Return the whole verifier width, including one target decision."""
    if price not in PRICES or len(probs) != 7 or room < 2:
        raise ValueError("Invalid DFlux policy input")
    prefix = mean = 1.0
    best, winner = 0.0, 2
    for i, p in enumerate(probs, start=1):
        if i >= room:
            break
        if not 0 <= p <= 1:
            return 2
        prefix *= p
        mean += prefix
        if i in KS:
            rate = mean / (1 + price * 0.01 * (i - 1))
            if rate > best:
                best, winner = rate, i + 1
    return winner


def probe(i, remaining):
    # Rotate the order every five offsets. Do not consult tokens or scores.
    k = KS[(i + i // 5) % len(KS)]
    return max(x for x in KS if x <= k and x < remaining)


def parse(rows, n=duo.N):
    ev.check(len(rows) == n - 2, "Missing DFlux decision")
    values = []
    elapsed = {k: [] for k in KS}
    for i, row in enumerate(rows):
        k, run, encoded, ns = row
        remaining = n - 1 - i
        ev.check(
            type(k) is int
            and k == probe(i, remaining)
            and type(run) is int
            and 0 <= run <= min(remaining - 1, 7)
            and ((type(ns) is int and ns > 0) if i < n - 3 else ns is None),
            "Changed prefix count or cost",
        )
        ev.check(
            isinstance(encoded, str)
            and len(encoded) == 56
            and encoded == bytes.fromhex(encoded).hex(),
            "Bad confidence bytes",
        )
        probs = struct.unpack("<7f", bytes.fromhex(encoded))
        ev.check(all(0 <= p <= 1 for p in probs), "Bad DFlux probability")
        values.append((probs, run))
        # Remove warm start and the shortened final blocks.
        if i >= 5 and remaining >= 8:
            elapsed[k].append(ns)
    ev.check(all(elapsed.values()), "No measured cost for a width")
    return values, {k: statistics.median(v) for k, v in elapsed.items()}


def path(values, price):
    i = 0
    route = []
    while i < len(values):
        probs, run = values[i]
        k = width(probs, len(values) + 1 - i, price) - 1
        m = min(k, run)
        route.append([k, m])
        i += 1 + m
    return route


def cost(route, ticks, n):
    stats = duo.schedule(route, "C", n)
    return sum(ticks[k] for k, _ in route) + stats["tail"] * ticks[1]


def hindsight(values, ticks):
    """Minimum modeled cost, known future matches, no choices past the end."""
    n = len(values)
    optimum = [0.0] * (n + 2)
    optimum[n] = ticks[1]
    for i in reversed(range(n)):
        optimum[i] = min(
            ticks[k] + optimum[i + 1 + min(k, values[i][1])] for k in KS if i + k <= n
        )
    return optimum[0]


def profile(rows, n=duo.N):
    values, ticks = parse(rows, n)
    times = {p: cost(path(values, p), ticks, n) for p in PRICES}
    oracle = hindsight(values, ticks)
    ev.check(0 < oracle <= min(times.values()) + 1, "Impossible lower envelope")
    best = min(PRICES, key=times.get)
    return {
        "median_ms": {str(k): v / 1e6 for k, v in ticks.items()},
        "modeled_ms": {str(k): v / 1e6 for k, v in times.items()},
        "oracle_ms": oracle / 1e6,
        "best": best,
        "gain_best_pct": 100 * (times[8] / times[best] - 1),
        "gain_oracle_pct": 100 * (times[8] / oracle - 1),
    }


def selection(profiles, name):
    ev.check(set(profiles) == set(duo.CASES) and name in profiles, "Need both cases")
    return next(p["best"] for other, p in profiles.items() if other != name)


def signature(serial, name):
    return ev.fingerprint(duo.stamp(serial["blocks"][name]["target"]))


def audit(d, folder, p, git):
    base, ctrl, sha, serial = duo.controls(folder, p, git)
    retrieval_check.provenance(d, base, SOURCE, git, builds=search_check.BUILDS)
    original = ev.read(folder / "dflux" / (p + ".json"))
    duo.verify(original, folder, p, git)
    prior = next(x["proof"] for x in original["runs"] if x["arm"] == "C")
    ev.check(
        d["capacity"] == 2048
        and d["profile"] == p
        and d["policy"] == duo.policy("C")
        and d["cache"] == sha == d["after"]
        and d["settings"] == duo.previous.settings(p)
        and d["options"] == duo.previous.options(p)
        and d["control"] == ev.fingerprint(ctrl["traces"])
        and d["serial"] == serial["verified"]
        and d["original"] == original["verified"]
        and [d["prompts"][k] for k in duo.CASES] == list(duo.previous.IDS)
        and len({b["kernel"]["commit"] for b in d["build"].values()}) == 1
        and set(d["cases"]) == set(duo.CASES)
        and duo.positive(d["peak"]),
        "Wrong model",
    )
    profiles = {name: profile(c["rows"]) for name, c in d["cases"].items()}
    out = {}
    for name, c in d["cases"].items():
        other = selection(profiles, name)
        values, _ = parse(c["rows"])
        target = serial["blocks"][name]["target"]
        ev.sha(c["guesses"])
        sig = signature(serial, name)
        ev.check(
            c["target"] == sig
            and c["prices"] == {"A": 8, "B": other}
            and set(c["proof"]) == {"A", "B"}
            and c["proof"]["A"] == prior[name],
            "Changed reference, variation or price",
        )
        result = profiles[name]
        for key, item in c["proof"].items():
            price = c["prices"][key]
            rows = item["events"]
            stats = duo.schedule(rows, "C")
            ev.check(
                item["candidate"]["shape"] == [len(rows), 7] and item["target"] == sig,
                "Changed target or omitted predictions",
            )
            for field in ("ids", "confidence"):
                ev.sha(item["candidate"][field])
            result[key] = {
                "price": price,
                "stats": stats,
                "matches_replay": path(values, price) == rows,
                "time_ns": [],
            }
        if other == 8:
            ev.check(c["proof"]["A"] == c["proof"]["B"], "Control replay changed")
        for key, t in zip(ORDER, c["times"], strict=True):
            ev.check(
                t["arm"] == key
                and t["events"] == ev.fingerprint(c["proof"][key]["events"])
                and t["cache"] == ev.fingerprint(target["cache"])
                and t["output"] == target["output"]
                and all(duo.positive(t[k]) for k in ("first_ns", "last_ns", "total_ns"))
                and t["first_ns"] < t["last_ns"] <= t["total_ns"],
                "Changed timing, schedule or cache",
            )
            result[key]["time_ns"].append(t["total_ns"])
        a, b = (result[k]["time_ns"] for k in "AB")
        result["measured_pct"] = 100 * (sum(a) / sum(b) - 1)
        result["halves_pct"] = [100 * (s / t - 1) for s, t in zip(a, b, strict=True)]
        out[name] = result
    totals = {k: sum(sum(v[k]["time_ns"]) for v in out.values()) for k in "AB"}
    return {
        "by_case": out,
        "ns": totals,
        "rate": {k: 4 * duo.N * 1e9 / v for k, v in totals.items()},
        "pct": 100 * (totals["A"] / totals["B"] - 1),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=OUT)
    parser.add_argument("--inputs", type=Path, default=OUT.parent)
    parser.add_argument("--git", action="store_true")
    parser.add_argument("--write", action="store_true")
    a = parser.parse_args()
    result = {}
    builds = set()
    for p in duo.PROFILES:
        d = ev.read(a.folder / (p + ".json"))
        builds.add(ev.fingerprint(d["build"]))
        result[p] = audit(d, a.inputs, p, a.git)
        print(p, result[p]["rate"], result[p]["pct"])
    ev.check(len(builds) == 1, "Different kernel packages")
    path_out = a.folder / "summary.json"
    body = json.dumps(result, allow_nan=False, indent=2, sort_keys=True) + "\n"
    if a.write:
        path_out.write_bytes(body.encode())
    ev.check(path_out.read_bytes() == body.encode(), "Changed summary")
