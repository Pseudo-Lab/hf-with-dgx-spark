"""Compare adaptive proposals on the same 24 GPUwerk requests, including both tags."""

import argparse
import json
from pathlib import Path

import compact_mtp_check as common
import dash_check as dash
import evidence as ev
import public_panel as panel
import public_suite as suite
import retrieval_check
import search_check

OUT = ev.OUT.parent / "draft-public"
PROFILES = ("channel4", "lossless-plus", "ring-mid")
ORDER = "ABCCBA"
STOCK = "fdf95b7df8b033fb399b55adceb3e8017fc13c765a7ef35451585b6e69d2c188"
N = 512
SOURCES = (
    common.SOURCES
    | dash.SOURCES
    | {
        "draft_public_run.py",
        "draft_public_check.py",
        "public_suite.py",
        "public_panel.py",
        "compact_mtp_run.py",
        "matchup.py",
        "community_summary.py",
        "quick_suite.py",
    }
)


def stock(a):
    base = ev.read(a.panel.parent / "public-reference.json")
    panel.fingerprint(base)
    ev.check(
        base["verified"] == STOCK
        and base["traces_sha256"]
        == ev.fingerprint(ev.read(a.records / "reference.json")["traces"]),
        "Changed Transformers public control",
    )
    panel.matchup.community.public(base["public"])
    return base["public"]


def config(key):
    ev.check(key in set(ORDER), "Invalid proposal plan")
    return {
        "wide_suffix": True,
        "thresholds": None if key == "A" else [0.33, 0.6],
        "rust_shortlist": key != "A",
        "ko_prefix": None if key == "A" else 65536,
    }


def mode(key):
    return "series" if key == "C" else "mtp"


def condition(sample, key, profile, control):
    ev.check(
        sample["key"] == key
        and sample["policy"] == config(key)
        and sample["method"] == mode(key),
        "Wrong draft policy",
    )
    core = sample["model"]
    prefix = config(key)["ko_prefix"]
    # Use the compact layout check only for the proposal size and its ID map.
    ev.check(
        core["layout"] == common.layout(prefix)
        and core["settings"] == common.settings(profile, "rust")
        and core["arm"] == "rust"
        and core["traces"] == ev.fingerprint(control["traces"])
        and core["packed_layers"] == 4
        and core["prefill_bytes"] == common.greedy_check.RESIDENT
        and type(core["peak"]) is int
        and core["peak"] >= core["prefill_bytes"] + core["layout"]["draft_bytes"]
        and type(core["setup_ns"]) is int
        and core["setup_ns"] > 0,
        "Changed target, layout or proof",
    )


def validate_proof(proof, base, lossless):
    logits = positions = caches = 0
    for ref, t in zip(base["samples"], proof, strict=True):
        count = t["tokens"]
        ev.check(
            type(count) is int
            and 2 <= count <= N
            and type(t["eos"]) is bool
            and (count == N or t["eos"])
            and t["tag"] == ref["tag"]
            and t["input"] == ref["ids_sha256"],
            "Unmatched public input or stop",
        )
        if lossless:
            ev.check(
                t["output"] == ref["output_sha256"]
                and count == ref["output_tokens"]
                and t["eos"] == (ref["stop"] == "stop"),
                "Changed original answer",
            )
        ev.sha(t["output"])
        ev.sha(t["logits"])
        positions += count
        logits += count * ev.V
        caches += ev.cache_size(t["cache"], ref["prompt_tokens"] + count - 1)
    return {"positions": positions, "logits": logits, "cache": caches}


def sample(x, t, ref):
    first, last, total = x["first_ns"], x["last_ns"], x["total_ns"]
    n = t["tokens"]
    ev.check(
        all(type(v) is int for v in (first, last, total))
        and 0 < first < last <= total
        and x["output"] == t["output"]
        and x["tokens"] == n
        and x["tag"] == t["tag"]
        and x["cache"] == ev.fingerprint(t["cache"]),
        "Changed answer, cache or time",
    )
    return {
        **{k: ref[k] for k in panel.matchup.IDS},
        "output_sha256": x["output"],
        "output_tokens": n,
        "stop": "stop" if t["eos"] else "length",
        "ttft_ms": first / 1e6,
        "total_ms": total / 1e6,
        "decode_tok_s": (n - 1) * 1e9 / (last - first),
    }


def rates(run, base, proof):
    ev.check(run["proof"] == ev.fingerprint(proof), "Missing proof")
    totals = {}
    events = []
    records = []
    for x, t, ref in zip(run["timed"], proof, base["samples"], strict=True):
        events.append(x["events"])
        hits = dash.events(x["events"], x["tokens"], N, run["method"])
        for k, v in hits.items():
            totals[k] = totals.get(k, 0) + v
        records.append(sample(x, t, ref))
    ev.check(run["schedule"] == ev.fingerprint(events), "Changed verification schedule")
    return {
        "source": suite.SOURCE,
        "sha256": suite.BENCH_SHA,
        "samples": records,
    }, totals


def by_prompt(x, y):
    return {
        "all": panel.contrasts(x, y),
        "decode": panel.contrasts(
            x, y, metric=lambda rows: search_check.aggregate(rows)["decode_tok_s"]
        ),
    }


def summarize(d, base, ctrl):
    profile = d["profile"]
    proof = d["proof"]
    result = {"verified": validate_proof(proof, base, profile == "lossless-plus")}
    runs = {key: [] for key in "ABC"}
    hist = {}
    stamps = {}
    for i, (trial, key) in enumerate(zip(d["runs"], ORDER, strict=True)):
        condition(trial, key, profile, ctrl)
        public, totals = rates(trial, base, proof)
        ev.check(
            trial["trace"] is (i < 3)
            and trial["schedule"] == stamps.setdefault(key, trial["schedule"])
            and hist.setdefault(key, totals) == totals,
            "Different pass type or timing workload",
        )
        runs[key].append(public)
    samples = {}
    for key, items in runs.items():
        samples[key], pooled = panel.scores(base, items)
        result[key] = {
            "pooled": pooled,
            "passes": [search_check.aggregate(x["samples"]) for x in items],
            "work": hist[key],
            "peak": max(t["model"]["peak"] for t in d["runs"] if t["key"] == key),
        }
    result["comparisons"] = {}
    for one, two in ("AB", "BC", "AC"):
        paired = by_prompt(samples[two], samples[one])
        paired["passes"] = [
            by_prompt(b["samples"], a["samples"])
            for a, b in zip(runs[one], runs[two], strict=True)
        ]
        result["comparisons"][two + "_vs_" + one] = paired
    result["vs_original"] = by_prompt(samples["C"], base["samples"])
    return result


def audit(d, refs, base, git):
    retrieval_check.provenance(d, refs[0], SOURCES, git, builds=search_check.BUILDS)
    ev.check(
        d["profile"] in PROFILES
        and d["capacity"] == 2048
        and d["depth"] == 7
        and d["bits"] == common.expert_check.PACK
        and d["control"] == ev.fingerprint(refs[1])
        and d["baseline"] == STOCK
        and d["cache"] == refs[3]
        and len({b["kernel"]["commit"] for b in d["build"].values()}) == 1,
        "Wrong targets or package",
    )
    return summarize(d, base, refs[1])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    common.q.args(p)
    p.add_argument("folder", type=Path, nargs="?", default=OUT)
    p.add_argument("--profile", choices=PROFILES, default="channel4")
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    d = ev.read(a.folder / (a.profile + ".json"))
    ev.check(a.profile == d["profile"], "Wrong file")
    result = audit(d, common.references(a, a.profile), stock(a), a.git)
    dst = a.folder / (a.profile + "-summary.json")
    text = json.dumps(result, sort_keys=True, allow_nan=False, indent=2) + "\n"
    if a.write:
        dst.write_text(text)
    ev.check(dst.read_text() == text, "Changed public draft report")
    print(a.profile, result["verified"])
    for key in "ABC":
        print(key, result[key]["pooled"], result[key]["work"])


if __name__ == "__main__":
    main()
