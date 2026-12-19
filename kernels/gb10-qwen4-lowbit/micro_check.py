"""Verify the Qwen4 four-bit microscale payload, quality and timings offline."""

import argparse
import json
import math
from pathlib import Path

import evidence as ev
import expert_check
import final_summary
import greedy_check
import h16_answers_check as prior_check
import holdout
import retrieval_check
import rust_check
import search_check

OUT = ev.OUT.parent / "microscale"
PROFILE = "microscale"
SHAPES = prior_check.mma.SHAPES
SOURCES = prior_check.SOURCES | {
    "micro_run.py",
    "micro_reference.py",
    "micro_check.py",
    "wiki_trace.py",
    "response_time.py",
    "response_check.py",
    "final_eval.py",
    "rust_evaluation.py",
    "rust_check.py",
}
EXPERT_BYTES = 16_106_127_360
PEER = prior_check.mma.inv.BASE


def controls(records, panel, folder, git):
    ref = ev.read(records / "reference.json")
    ev.validate(ref, ref)
    base = ev.read(panel / "reference.json")
    final_summary.audit(base, base, ref, git)
    prior, _ = prior_check.paired_control(folder, PEER, records, base, git)
    return ref, base, prior


def _verify(d, ref, git):
    retrieval_check.provenance(d, ref, SOURCES, git, builds=search_check.BUILDS)
    ev.check(
        len({v["kernel"]["commit"] for v in d["build"].values()}) == 1
        and d["profile"] == PROFILE,
        "Wrong build or profile",
    )


def weights(d, ref, prior, git):
    _verify(d, ref, git)
    for key in ("cache", "non_expert", "prior_non_expert"):
        ev.sha(d[key])
    storage = prior["storage"]
    total = (
        prior["model_bytes"]
        - storage["expert_codes_bytes"]
        - storage["expert_metadata_bytes"]
        + EXPERT_BYTES
    )
    ev.check(
        d["prior"] == prior["verified"]
        and d["non_expert"] == d["prior_non_expert"]
        and d["model_bytes"] == total
        and total < d["cache_bytes"] < total + 2**20
        and total <= d["peak"]
        and all(
            ev.finite(d[k]) and d[k] > 0 for k in ("convert_s", "save_s", "load_s")
        ),
        "Changed non-experts, payload or cache",
    )
    rows = d["matrices"]
    ev.check(len(rows) == 80, "Expected all 80 expert matrices")
    for index, (v, shape) in enumerate(zip(rows, SHAPES, strict=True)):
        e, m, k = shape
        ev.check(
            v["index"] == index
            and v["matrix"] == ("gate_up_proj", "down_proj")[index % 2]
            and v["expert"] == (index // 2 * 73 + index % 2 * 127 + 9) % 256
            and v["cpu_words"] == 16 * k // 8
            and v["cpu_sha256"] == v["rust_sha256"]
            and v["values"] == v["bytes"] * 2 == e * m * k
            and v["first"] == (29 * (index // 2) + index % 2 * 13) % 128
            and v["sample"] * 128 == e * m * k
            and v["packed"] == v["reloaded"],
            "Wrong codec audit",
        )
        for field in ("packed", "cpu_sha256", "decoded"):
            ev.sha(v[field])
        ev.check(
            all(
                ev.finite(v[name]) and v[name] >= 0
                for name in ("ordinary", "midmax", "parity")
            )
            and ev.finite(v["reference_power"])
            and v["reference_power"] > 0,
            "Bad weight error",
        )
    ev.check(sum(v["bytes"] for v in rows) == EXPERT_BYTES, "Wrong expert footprint")
    result = {}
    for name in ("gate_up_proj", "down_proj", "all"):
        sub = [v for v in rows if name == "all" or v["matrix"] == name]
        power = math.fsum(v["reference_power"] for v in sub)
        result[name] = {
            "sample": sum(v["sample"] for v in sub),
            "cpu_words": sum(v["cpu_words"] for v in sub),
            "values": sum(v["values"] for v in sub),
            "bytes": sum(v["bytes"] for v in sub),
            "better_than_midmax": sum(v["parity"] < v["midmax"] for v in sub),
            **{
                key: math.fsum(v[key] for v in sub) / power
                for key in ("ordinary", "midmax", "parity")
            },
        }
    return result


def classic(d, payload, ref, git):
    _verify(d, ref, git)
    ev.check(
        d["weights"] == payload["verified"] and d["traces"].keys() == ev.CASES.keys(),
        "Incomplete classic trace",
    )
    for key, val in d["traces"].items():
        ev.trace(val, key)
    return ev.distribution(d["wiki"], exact=False)


def answers(d, payload, control, base, ref, git):
    _verify(d, ref, git)
    ev.check(
        d["calls"] == ["p4_up", "p4_down"] * 320
        and d["after"] == [v["packed"] for v in payload["matrices"]],
        "Unexpected capture or post-run payload",
    )
    return panel_results(d, payload, control, base)


def panel_results(d, payload, control, base):
    ev.check(
        d["control"] == base["verified"]
        and d["weights"] == payload["verified"]
        and d["classic"] == control["verified"]
        and d["traces"] == ev.fingerprint(control["traces"])
        and d["inputs"] == holdout.INPUT_SHA
        and d["depth"] == 7
        and d["projection_bits"] == expert_check.PACK
        and d["draft_bytes"] == expert_check.draft_bytes(expert_check.PACK)
        and d["packed_layers"] == 4
        and d["prefill_bytes"] == greedy_check.RESIDENT
        and d["peak"] >= d["prefill_bytes"] + d["draft_bytes"],
        "Unexpected draft or traces",
    )
    holdout.validate(d, base)
    for x, y in zip(d["results"], base["results"], strict=True):
        ev.check(
            set(x) == set(y) and (x["logits_sha256"] != y["logits_sha256"] or x == y),
            "Changed answer fields",
        )
        if x["task"] == "kmmlu":
            ev.check(
                len(x["option_logits"]) == 4
                and all(ev.finite(v) for v in x["option_logits"])
                and x["letter"] in ("A", "B", "C", "D", "other")
                and (not x["correct"] or x["letter"] != "other"),
                "Invalid graded letter",
            )
            flags = ("first", "choice")
        else:
            flags = ("last_number", "tagged")
        ev.check(all(type(x[k]) is bool for k in flags), "Wrong grading fields")
    return rust_check.detail(d, d["results"], wide=True, screened=False)


def outcomes(a, b):
    result = {}
    for name in ("all", "kmmlu", "ko", "en"):
        left, right = [
            [v for v in run["results"] if name == "all" or v["task"] == name]
            for run in (a, b)
        ]
        result[name] = {
            **ev.transitions(left, right),
            "baseline": sum(x["correct"] for x in left),
            "requests": len(left),
            "same_ids": sum(
                x["output_sha256"] == y["output_sha256"]
                for x, y in zip(left, right, strict=True)
            ),
            "same_logits": sum(
                x["logits_sha256"] == y["logits_sha256"]
                for x, y in zip(left, right, strict=True)
            ),
        }
    return result


def report(a):
    ref, base, prior = controls(a.records, a.panel, a.parity, a.git)
    payload, c, run = [
        ev.read(a.folder / (n + ".json")) for n in ("weights", "classic", "answers")
    ]
    summary = {
        "error": weights(payload, ref, prior, a.git),
        "classic": classic(c, payload, ref, a.git),
        "speed": answers(run, payload, c, base, ref, a.git),
        "original": outcomes(base, run),
        "wiki_original": ev.distribution(ref["wiki"], exact=True),
    }
    for name in (PEER, "parity-h16", "polish-h16"):
        meta, labels = prior_check.paired_control(
            a.parity.parent / "h16-refit" if name == "polish-h16" else a.parity,
            name,
            a.records,
            base,
            a.git,
        )
        summary[name] = outcomes(labels, run)
        summary["wiki_" + name] = ev.distribution(meta["wiki"], exact=False)
    if a.regrade:
        final_summary.regrade(*a.regrade, run)
    raw = (
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode()
    dst = a.folder / "summary.json"
    if a.write:
        dst.write_bytes(raw)
    ev.check(dst.read_bytes() == raw, "Stale microscale statistics")
    print(
        "Verified",
        summary["speed"]["positions"],
        "generated IDs and 80 expert matrices",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=OUT)
    p.add_argument("--panel", type=Path, default=ev.OUT.parent / "holdout")
    p.add_argument("--parity", type=Path, default=ev.OUT.parent / "parity-model")
    p.add_argument("--records", type=Path, default=ev.OUT)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    p.add_argument("--regrade", nargs=2, type=Path)
    report(p.parse_args())
