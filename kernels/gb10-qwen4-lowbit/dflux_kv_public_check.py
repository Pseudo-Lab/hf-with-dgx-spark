"""Audit DFlux proposals and prefix-bounded draft attention on 24 public requests."""

import argparse
import json
import sys
from pathlib import Path

import dflux_cost_check as cost
import dflux_kv_check as short
import dflux_public_check as panel
import evidence as ev

OUT = panel.ROOT / "dflux-kv-public"
ORDER = cost.ORDER
SOURCES = cost.SOURCES | short.SOURCE | {"dflux_kv_public_check.py"}
GRAPHS = {"A": list(range(1, 9)), "B": [1], "C": list(short.LIMITS)}


def policy(key):
    return {**cost.policy("A"), "shared_graph": key != "A", "compact_kv": key == "C"}


def references(root, git):
    d = ev.read(root / "dflux-kv/channel4.json")
    short.audit(d, root, "channel4", git)
    prior = ev.read(root / "dflux-public/result.json")
    panel.verify(prior, root, git)
    stock, refs, oracle = panel.controls(root, False)
    return d, prior, stock, refs, oracle


def match(runs):
    for i, x in enumerate(runs):
        key = x["arm"]
        ev.check(
            x["graphs"] == GRAPHS[key]
            and all(type(n) is int for n in x["graphs"])
            and type(x["windows"]) is int
            and x["windows"] == (0 if key == "A" else len(x["graphs"])),
            "Unexpected DFlux graph or window count",
        )
        if i >= 3:
            ev.check("confidence" not in x, "Unexpected probability replay")
            continue
        ev.check(
            len(x["confidence"]) == len(x["timed"]) == 24, "Missing probability tensor"
        )
        for (n, sha), row in zip(x["confidence"], x["timed"], strict=True):
            ev.check(
                type(n) is int and n == len(bytes.fromhex(row["code"])) > 0,
                "Lost probability rows",
            )
            ev.sha(sha)
    for k in ("schedule", "guesses", "confidence", "free"):
        ev.check(runs[1][k] == runs[2][k], "Compact window changed " + k)


def audit(d, root, git):
    return cost.audit(d, root, git, kv=sys.modules[__name__])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", nargs="?", type=Path, default=OUT)
    p.add_argument("--inputs", type=Path, default=panel.ROOT)
    p.add_argument("--write", action="store_true")
    p.add_argument("--git", action="store_true")
    a = p.parse_args()
    result = audit(ev.read(a.folder / "result.json"), a.inputs, a.git)
    target = a.folder / "summary.json"
    raw = json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if a.write:
        target.write_bytes(raw.encode())
    ev.check(target.read_bytes() == raw.encode(), "Changed DFlux KV results")
    for pair in ("BA", "CB", "CA"):
        print(pair, result[pair]["all"])
