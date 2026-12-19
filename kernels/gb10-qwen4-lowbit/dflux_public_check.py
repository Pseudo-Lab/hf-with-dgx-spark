"""Audit DFlux against the same Channel4 decision trace as compact MTP7."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import dflux_check as duo
import draft_public_check as trial
import evidence as ev
import retrieval_check
import search_check

SOURCE = trial.SOURCES | duo.SOURCES | {"dflux_public_check.py", "dflux_public_run.py"}
PROFILE = "channel4"
ORDER = "ABBA"
N = trial.N
ROOT = ev.OUT.parent
OUT = ROOT / "dflux-public"


def controls(inputs, git):
    args = SimpleNamespace(
        panel=inputs / "holdout",
        records=inputs / "lowbit",
        micro=inputs / "microscale",
        parity=inputs / "parity-model",
        git=git,
    )
    stock = trial.stock(args)
    refs = trial.common.references(args, PROFILE)
    prior = ev.read(inputs / "draft-public" / (PROFILE + ".json"))
    ev.check(prior["profile"] == PROFILE, "Wrong previous run")
    trial.audit(prior, refs, stock, git)
    ev.check(
        all(x["tokens"] == N and not x["eos"] for x in prior["proof"]),
        "This analysis requires untruncated verification blocks",
    )
    return stock, refs, prior


def policy(arm):
    ev.check(arm in ("A", "B"), "Invalid crossover arm")
    if arm == "A":
        return {**duo.policy("A"), "wide_suffix": True}
    return duo.policy("C")


def encode(events):
    return bytes(16 * k + m for k, m in events).hex()


def old_events(prior):
    old = next(r for r in prior["runs"] if r["key"] == "B")
    return [encode([v[1:3] for v in row["events"]]) for row in old["timed"]]


def counts(key, code, free=None, limit=N):
    buf = bytes.fromhex(code)
    ev.check(
        buf.hex() == code and key in ("A", "B") and bool(buf), "Bad event encoding"
    )
    values = [divmod(v, 16) for v in buf]
    stats = duo.schedule(values, "A" if key == "A" else "C", limit)
    if key == "A":
        ev.check(free is None, "MTP proposes sequentially")
        return stats
    possible = bytes.fromhex(free)
    ev.check(
        possible.hex() == free and len(possible) == len(buf),
        "Missing parallel predictions",
    )
    left = limit - 1
    extra = cut = 0
    for (k, m), p in zip(values, possible, strict=True):
        ev.check(
            0 <= p <= min(7, left - 1) and m == min(k, p),
            "Impossible parallel agreement",
        )
        left -= 1 + m
        extra += p - m
        cut += int(p > m)
    return {**stats, "matching_beyond_width": extra, "width_limited": cut}


def add(counts):
    ev.check(
        counts and all(row.keys() == counts[0].keys() for row in counts),
        "Incomplete stats",
    )
    return {k: sum(row[k] for row in counts) for k in counts[0]}


def verify_run(x, key, j, ctrl, prior, stock):
    ev.check(
        x["arm"] == key
        and x["policy"] == policy(key)
        and x["proof"] == ev.fingerprint(prior["proof"])
        and x["short"] == ev.fingerprint(ctrl["traces"])
        and x["recheck"] is (j < 2)
        and type(x["captures"]) is int
        and x["captures"] == (0 if key == "A" else 8)
        and x["blocks"] == ([] if key == "A" else [4] * 20)
        and all(duo.positive(x[t]) for t in ("peak", "setup_ns", "draft_bytes"))
        and x["peak"] >= x["draft_bytes"] + x["prefill_bytes"]
        and x["prefill_bytes"] == trial.common.greedy_check.RESIDENT,
        "Changed proposal or verification",
    )
    codes = [t["code"] for t in x["timed"]]
    ev.check(
        len(codes) == 24 and ev.fingerprint(codes) == x["schedule"],
        "Incomplete schedule",
    )
    if key == "A":
        ev.check(codes == old_events(prior), "Different MTP7 work")
    samples = [
        trial.sample(t, e, r)
        for t, e, r in zip(x["timed"], prior["proof"], stock["samples"], strict=True)
    ]
    return {
        "samples": samples,
        "source": trial.suite.SOURCE,
        "sha256": trial.suite.BENCH_SHA,
    }


def group(timed, free, stock):
    summary = {}
    for key in ("A", "B"):
        all_rows = []
        for i, (code, src) in enumerate(zip(timed[key], stock["samples"], strict=True)):
            row = counts(key, code, free[i] if key == "B" else None)
            all_rows.append((src["kind"], row))
        summary[key] = {
            "total": add([r for _, r in all_rows]),
            "kind": {
                label: add([r for tag, r in all_rows if tag == label])
                for label in sorted({k for k, _ in all_rows})
            },
        }
    return summary


def verify(d, inputs, git):
    stock, refs, prior = controls(inputs, git)
    ref, ctrl, _, sha = refs
    retrieval_check.provenance(d, ref, SOURCE, git, builds=search_check.BUILDS)
    ev.check(
        d["profile"] == PROFILE
        and d["order"] == ORDER
        and d["capacity"] == 2048
        and d["prior"] == prior["verified"]
        and d["before"] == d["after"] == sha
        and d["settings"] == trial.common.settings(PROFILE, "rust")
        and len({k["kernel"]["commit"] for k in d["build"].values()}) == 1,
        "Changed target, controls or build",
    )
    result = {"proof": trial.validate_proof(prior["proof"], stock, False)}
    ev.check(
        result["proof"]["positions"] == 24 * N and len(d["free"]) == 24,
        "Missing public comparisons",
    )
    public = {k: [] for k in "AB"}
    stamps = {}
    codes = {}
    for j, (run, k) in enumerate(zip(d["runs"], ORDER, strict=True)):
        public[k].append(verify_run(run, k, j, ctrl, prior, stock))
        row = [t["code"] for t in run["timed"]]
        signature = (run["schedule"], run["draft_bytes"])
        ev.check(
            stamps.setdefault(k, signature) == signature
            and codes.setdefault(k, row) == row,
            "Different proposal work on reverse pass",
        )
    result["work"] = group(codes, d["free"], stock)
    ev.sha(d["guesses"])
    branches = {}
    for k, rows in public.items():
        samples, pooled = trial.panel.scores(stock, rows)
        result[k] = {
            "pooled": pooled,
            "passes": [search_check.aggregate(t["samples"]) for t in rows],
            "peak": max(x["peak"] for x in d["runs"] if x["arm"] == k),
            "draft_bytes": stamps[k][1],
            "setup_ns": [x["setup_ns"] for x in d["runs"] if x["arm"] == k],
        }
        branches[k] = samples
    result["comparison"] = trial.by_prompt(branches["B"], branches["A"])
    result["pairs"] = [
        trial.by_prompt(b["samples"], a["samples"])
        for a, b in zip(public["A"], public["B"], strict=True)
    ]
    result["by_kind"] = {}
    for name in result["work"]["A"]["kind"]:
        result["by_kind"][name] = {
            k: search_check.aggregate([r for r in rows if r["kind"] == name])
            for k, rows in branches.items()
        }
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", nargs="?", type=Path, default=OUT)
    p.add_argument("--inputs", type=Path, default=ROOT)
    p.add_argument("--write", action="store_true")
    p.add_argument("--git", action="store_true")
    a = p.parse_args()
    summary = verify(ev.read(a.folder / "result.json"), a.inputs, a.git)
    target = a.folder / "summary.json"
    body = json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if a.write:
        target.write_bytes(body.encode())
    ev.check(target.read_bytes() == body.encode(), "Changed public DFlux comparison")
    print(summary["comparison"], summary["work"]["B"]["total"])
