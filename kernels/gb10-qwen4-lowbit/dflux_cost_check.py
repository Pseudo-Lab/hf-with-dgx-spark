"""Compare DFlux verification penalties and proposal table sizes at fixed target precision."""

import argparse
import json
from pathlib import Path

import dflux_decision as calibration
import dflux_public_check as panel
import evidence as ev
import retrieval_check
import search_check

OUT = panel.ROOT / "dflux-cost"
ORDER = "ABCCBA"
KEYS = "ABC"
SOURCES = (
    panel.SOURCE | calibration.SOURCE | {"dflux_cost_run.py", "dflux_cost_check.py"}
)
POLICIES = {"A": (8, None), "B": (4, None), "C": (4, 65536)}


def policy(key):
    price, rows = POLICIES[key]
    return {**panel.policy("B"), "cost": price, "ko_prefix": rows}


def references(root, git):
    d = ev.read(root / "dflux-decision/channel4.json")
    choice = calibration.audit(d, root, "channel4", git)
    ev.check(
        all(c["best"] == 4 for c in choice["by_case"].values()),
        "Changed development inputs",
    )
    prior = ev.read(root / "dflux-public/result.json")
    panel.verify(prior, root, git)
    stock, refs, oracle = panel.controls(root, False)
    return d, prior, stock, refs, oracle


def receipts(d, base, *, kv=None):
    ev.check(
        "".join(x["arm"] for x in d["runs"]) == ORDER and len(d["runs"]) == 6,
        "Changed comparison order",
    )
    old = next(x for x in base["runs"] if x["arm"] == "B")
    history = {}
    for i, (run, k) in enumerate(zip(d["runs"], ORDER, strict=True)):
        ev.check(
            run["arm"] == k
            and run["policy"] == (policy(k) if kv is None else kv.policy(k))
            and run["recheck"] is (i < 3)
            and len(run["timed"]) == 24
            and run["captures"] == (8 if kv is None else len(kv.GRAPHS[k]))
            and type(run["captures"]) is int
            and run["blocks"] == [4] * 20
            and run["prefill_bytes"] == old["prefill_bytes"]
            and all(
                panel.duo.positive(run[key])
                for key in ("peak", "setup_ns", "draft_bytes")
            )
            and run["peak"] >= run["draft_bytes"] + run["prefill_bytes"]
            and run["proof"] == old["proof"]
            and run["short"] == old["short"],
            "Changed generation settings",
        )
        size = (
            old["draft_bytes"]
            if kv is not None or k != "C"
            else old["draft_bytes"] - (248320 - 72480) * 288 + 72480 * 8
        )
        ev.check(run["draft_bytes"] == size, "Wrong proposal footprint")
        codes = [r["code"] for r in run["timed"]]
        ev.check(ev.fingerprint(codes) == run["schedule"], "Changed decisions")
        if i < 3:
            ev.sha(run["guesses"])
            free = run["free"]
            ev.check(len(free) == 24, "Missing future agreement")
            history[k] = (codes, free)
            if k == "A":
                ev.check(
                    run["guesses"] == base["guesses"]
                    and free == base["free"]
                    and run["schedule"] == old["schedule"],
                    "Lost original DFlux baseline",
                )
        else:
            ev.check(
                "guesses" not in run and "free" not in run and history[k][0] == codes,
                "Changed reverse verification schedule",
            )
    return history


def audit(d, root, git, *, kv=None):
    small, base, stock, refs, oracle = (references if kv is None else kv.references)(
        root, git
    )
    ref, _, _, sha = refs
    retrieval_check.provenance(
        d, ref, SOURCES if kv is None else kv.SOURCES, git, builds=search_check.BUILDS
    )
    ev.check(
        d["profile"] == "channel4"
        and d["order"] == ORDER
        and d["capacity"] == 2048
        and d["before"] == d["after"] == sha
        and d["development"] == small["verified"]
        and d["public"] == base["verified"]
        and d["settings"] == base["settings"]
        and len({p["kernel"]["commit"] for p in d["build"].values()}) == 1,
        "Different input or build",
    )
    history = receipts(d, base, kv=kv)
    if kv is not None:
        kv.match(d["runs"])
    return analyze(d, stock, oracle, history)


def analyze(d, stock, oracle, history):
    groups = {k: [] for k in KEYS}
    for run in d["runs"]:
        groups[run["arm"]].append(
            {
                "samples": [
                    panel.trial.sample(t, e, r)
                    for t, e, r in zip(
                        run["timed"], oracle["proof"], stock["samples"], strict=True
                    )
                ],
                "source": panel.trial.suite.SOURCE,
                "sha256": panel.trial.suite.BENCH_SHA,
            }
        )
    result = {
        "proof": panel.trial.validate_proof(oracle["proof"], stock, False),
        "methods": {},
    }
    all_rows = {}
    for k, passes in groups.items():
        codes, free = history[k]
        work = [panel.counts("B", code, p) for code, p in zip(codes, free, strict=True)]
        all_rows[k], pooled = panel.trial.panel.scores(stock, passes)
        result["methods"][k] = {
            "work": panel.add(work),
            "pooled": pooled,
            "passes": [search_check.aggregate(r["samples"]) for r in passes],
            "bytes": next(r["draft_bytes"] for r in d["runs"] if r["arm"] == k),
            "peak": max(r["peak"] for r in d["runs"] if r["arm"] == k),
        }
    for key in ("BA", "CB", "CA"):
        a, b = key
        result[key] = panel.trial.by_prompt(all_rows[a], all_rows[b])
        result[key]["pairs"] = [
            panel.trial.by_prompt(x["samples"], y["samples"])
            for x, y in zip(groups[a], groups[b], strict=True)
        ]
    return result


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
    ev.check(target.read_bytes() == raw.encode(), "Different DFlux cost results")
    for pair in ("BA", "CB", "CA"):
        print(pair, result[pair]["all"])
