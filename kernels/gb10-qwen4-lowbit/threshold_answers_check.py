"""Compare MTP7 proposal cutoffs on the same 450 channel4 generations."""

import argparse
import json
from pathlib import Path

import compact_mtp_check as common
import compact_timing
import evidence as ev
import holdout
import retrieval_check
import search_check
import threshold_check as probe

ORDER = "ACCA"
TARGET = "channel4"
SOURCES = probe.common.SOURCES | {
    "threshold_answers_run.py",
    "threshold_answers_check.py",
    "threshold_check.py",
    "compact_mtp_run.py",
    "compact_timing.py",
    "answer_time.py",
    "paired.py",
}


def pilot(a, refs):
    d = ev.read(a.folder / "channel4.json")
    old = ev.read(a.panel.parent / "short-mixer/channel4.json")
    summary = probe.audit(d, refs, old, a.git)
    ev.check(
        summary == ev.read(a.folder / "summary.json") and summary["selected"] == "C",
        "Cutoffs do not qualify",
    )
    return d


def limits(key):
    ev.check(key in set(ORDER), "Not the selected proposal rule")
    return None if key == "A" else probe.CUTS[key]


def preflight(row, key, prior):
    ev.check(
        row["condition"] == key
        and row["thresholds"] == limits(key)
        and row["wide_suffix"] is True
        and row["rust_shortlist"] is False
        and row["proof"] == ev.fingerprint(prior["proof"])
        and row["schedule"]
        == ev.fingerprint({k: v["blocks"] for k, v in prior["events"][key].items()}),
        "Different branch rule, search, preflight or proposal sequence",
    )


def gates(d, refs, prior):
    _, ctrl, answers, sha = refs
    ev.check(
        len({v["kernel"]["commit"] for v in d["build"].values()}) == 1
        and d["profile"] == TARGET
        and d["pilot"] == prior["verified"]
        and d["inputs"] == holdout.INPUT_SHA
        and d["control"] == ev.fingerprint(ctrl)
        and d["cache"] == sha
        and d["answers"] == answers["verified"]
        and d["depth"] == 7
        and d["bits"] == common.expert_check.PACK
        and d["capacity"] == 2048
        and d["full"].keys() == set(ORDER)
        and len(d["runs"]) == len(ORDER),
        "Mixed models, treatments or controls",
    )
    for row, key in zip(d["runs"], ORDER, strict=True):
        preflight(row["preflight"], key, prior)
        common.account(row, TARGET, "rust", ctrl)


def detail(item, records, labels):
    return common.rust.detail(
        {"full": records, "timed": item["timed"]}, labels, wide=True, screened=False
    )


def summarize(runs, proofs, labels):
    result = {}
    for key, proof in proofs.items():
        pair = [m for m in runs if m["preflight"]["condition"] == key]
        a, b = pair
        pooled = common.rust.rates(a["timed"] + b["timed"], labels * 2)
        details = [detail(item, proof, labels) for item in pair]
        result[key] = {
            "pooled": pooled,
            "timing": [d["rates"]["all"] for d in details],
            "proposals": details[0]["proposals"],
            "positions": details[0]["positions"],
            "logits": details[0]["logits"],
            "peak": max(m["peak"] for m in pair),
        }
    paired = compact_timing.build(
        [{"arm": m["preflight"]["condition"], "timed": m["timed"]} for m in runs],
        labels,
        "AC",
    )["C"]
    effects = common.compare(result["A"]["pooled"]["all"], result["C"]["pooled"]["all"])
    ev.check(
        abs(effects["wall_seconds"] - paired["gain_pct"]) < 1e-9
        and paired["groups"] == 350,
        "Paired and pooled timings disagree",
    )
    return {"summary": result, "paired": paired, "gain_pct": effects}


def audit(d, refs, prior, git):
    retrieval_check.provenance(d, refs[0], SOURCES, git, builds=search_check.BUILDS)
    gates(d, refs, prior)
    return summarize(d["runs"], d["full"], refs[2]["results"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    common.q.args(p)
    p.add_argument("folder", nargs="?", type=Path, default=probe.OUT)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    refs = common.references(a, TARGET)
    prior = pilot(a, refs)
    d = ev.read(a.folder / "answers.json")
    result = audit(d, refs, prior, a.git)
    dst = a.folder / "effects.json"
    raw = json.dumps(result, indent=2, allow_nan=False, sort_keys=True) + "\n"
    if a.write:
        dst.write_text(raw)
    ev.check(dst.read_text() == raw, "Stale MTP7 cutoff results")
    print(result["paired"])
    for key, rec in result["summary"].items():
        print(key, rec["pooled"]["all"], rec["proposals"])


if __name__ == "__main__":
    main()
