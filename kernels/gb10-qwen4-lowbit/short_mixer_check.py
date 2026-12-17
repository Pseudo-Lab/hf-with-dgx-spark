"""Recompute short residual projection and end-to-end speed on frozen Qwen4 inputs."""

import argparse
import json
from pathlib import Path

import compact_mtp_check as source
import evidence as ev
import mixer_panel_check as panels
import retrieval_check
import search_check

OUT = ev.OUT.parent / "short-mixer"
MODELS = ("lossless-plus", "channel4")
WIDTHS = (1, 4, 8, 16)
ORDER = "ABBA"
CASES = {
    "short": 49,
    "code": 847,
    "code-c1r1n0": 61,
    "prose-c1r1n4": 59,
    "json-c1r1n8": 68,
    "reason-c1r1n10": 85,
}
SOURCES = (
    source.SOURCES
    | panels.SOURCES
    | {"short_mixer_check.py", "short_mixer_run.py", "public_suite.py"}
)


def names(profile, active):
    ev.check(profile in MODELS and type(active) is bool, "Wrong mixer switch")
    if not active:
        return []
    prefix = "mixer_" if profile == "lossless-plus" else "mixer_i8_"
    return [
        prefix + part + str(width)
        for width in (8,) * 8 + (16,)
        for _ in range(81)
        for part in ("down", "up")
    ]


def audit_width(rows, n, prior, fp):
    metrics = []
    ev.check(len(rows) == len(prior) == len(fp) == 81 and n in WIDTHS, "Missing mixer")
    for i, (r, b, f) in enumerate(zip(rows, prior, fp, strict=True)):
        metrics.append(panels.verify_layer(r, i, rows=n))
        ev.check(
            r["weights"] == b["weights"]
            and r.get("original", r["weights"]) == f["weights"],
            "Wrong layer weights",
        )
    ev.check(len({r["inputs"] for r in rows}) == 81, "Repeated samples")
    a, b = [sum(v[key] for v in metrics) for key in ("stripes_us", "rust_us")]
    return {
        "sums_us": [a, b],
        "ratio": a / b,
        "wins": sum(x["rust_us"] < x["stripes_us"] for x in metrics),
        "outputs": sum(x["outputs"] for x in metrics),
        "partials": sum(x["partials"] for x in metrics),
    }


def proof(t, n):
    ev.check(
        t["shape"] == [128, ev.V] and t["dtype"] == "torch.float32",
        "Wrong logits shape",
    )
    for key in ("output_sha256", "raw_sha256", "scores_sha256"):
        ev.sha(t[key])
    return ev.cache_size(t["cache"], n + 127)


def mask(t):
    record = dict(t)
    ids = record.pop("output")
    ev.tokens(ids, 128)
    ev.check(not set(ids).intersection(ev.EOS), "Unexpected EOS")
    record["output_sha256"] = ev.fingerprint(ids)
    return record


def rates(rows):
    ev.check(len(rows) > 0, "Missing clocks")
    total = sum(r["total_ms"] for r in rows)
    decode = sum(127000 / r["decode_tok_s"] for r in rows)
    return {
        "all_tok_s": 128000 * len(rows) / total,
        "decode_tok_s": 127000 * len(rows) / decode,
        "first_ms": sum(r["ttft_ms"] for r in rows) / len(rows),
        "generations": len(rows),
    }


def clock(row, t):
    first, total, rate = (row[k] for k in ("ttft_ms", "total_ms", "decode_tok_s"))
    ev.check(
        all(ev.finite(v) and v > 0 for v in (first, total, rate))
        and first + 127000 / rate <= total + 1e-5
        and row["output_sha256"] == t["output_sha256"],
        "Different generation or timing interval",
    )


def compare(a, b):
    return {k: (b[k] / a[k] - 1) * 100 for k in ("all_tok_s", "decode_tok_s")}


def answer(d, profile, ctrl):
    baseline = d["proof"]
    ev.check(baseline.keys() == CASES.keys(), "Unexpected input set")
    cache = 0
    for key, n in CASES.items():
        cache += proof(baseline[key], n)
        if key in ("short", "code"):
            ev.check(
                baseline[key] == mask(ctrl["traces"][key]), "Different classic traces"
            )
    samples = {"A": [], "B": []}
    sizes = {}
    result = []
    for arm, row in zip(ORDER, d["passes"], strict=True):
        ev.check(
            row["arm"] == arm
            and row["calls"] == names(profile, arm == "B")
            and row["proof"] == ev.fingerprint(baseline)
            and row["schedule"] == d["schedule"]
            and type(row["peak"]) is int
            and row["peak"] >= source.greedy_check.RESIDENT
            and row["settings"]
            == dict(source.settings(profile, "rust"), rust_short_mixer=arm == "B"),
            "Wrong projection graph, schedule or model outputs",
        )
        ev.sha(row["schedule"])
        timed = row["timed"]
        order = list(CASES) + list(reversed(CASES))
        ev.check([e["case"] for e in timed] == order, "Missing or reordered timing")
        for rec in timed:
            clock(rec, baseline[rec["case"]])
        samples[arm].extend(timed)
        result.append(rates(timed))
        sizes[arm] = max(sizes.get(arm, 0), row["peak"])
    ev.check(len({row["schedule"] for row in d["passes"]}) == 1, "Changed decisions")
    totals = {k: rates(v) for k, v in samples.items()}
    return {
        "times": totals,
        "change_pct": compare(totals["A"], totals["B"]),
        "by_order_pct": [compare(result[0], result[1]), compare(result[3], result[2])],
        "positions": len(CASES) * 128,
        "logits": len(CASES) * 128 * ev.V,
        "cache": cache,
        "peak": sizes,
        "runs": result,
        "by_case": {
            case: {
                arm: rates([r for r in items if r["case"] == case])
                for arm, items in samples.items()
            }
            for case in CASES
        },
    }


def inputs(panel, ref, git):
    original = ev.read(panel / "batch128/mixers.json")
    packed = ev.read(panel / "packed-mixer/mixers.json")
    panels.validate(packed, ref, git=git, original=original)
    return original["layers"], packed["layers"]


def audit(d, profile, refs, prior, git):
    ref, ctrl, _, sha = refs
    retrieval_check.provenance(d, ref, SOURCES, git, builds=search_check.BUILDS)
    ev.check(
        d["profile"] == profile
        and d["control"] == ev.fingerprint(ctrl)
        and d["cache"] == sha
        and d["input_seed"] == panels.SEED
        and d["layers"].keys() == {str(w) for w in WIDTHS}
        and len({v["kernel"]["commit"] for v in d["build"].values()}) == 1,
        "Wrong source, control or widths",
    )
    metrics = {
        str(w): audit_width(
            d["layers"][str(w)], w, prior[int(profile == "channel4")], prior[0]
        )
        for w in WIDTHS
    }
    return {"projections": metrics, "model": answer(d, profile, ctrl)}


def report(a):
    cases = {}
    summary = {}
    for p in MODELS:
        d = ev.read(a.folder / (p + ".json"))
        refs = source.references(a, p)
        if not cases:
            previous = inputs(a.panel.parent, refs[0], a.git)
        summary[p] = audit(d, p, refs, previous, a.git)
        samples = [r["inputs"] for v in d["layers"].values() for r in v]
        cases[p] = samples
        print(p, summary[p]["model"]["change_pct"])
    ev.check(
        cases[MODELS[0]] == cases[MODELS[1]], "Changed input values across formats"
    )
    dst = a.folder / "summary.json"
    raw = (
        json.dumps(
            summary, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True
        )
        + "\n"
    )
    if a.write:
        dst.write_text(raw)
    ev.check(raw == dst.read_text(), "Stale summary")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    source.q.args(p)
    p.add_argument("folder", type=Path, nargs="?", default=OUT)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    report(p.parse_args())
