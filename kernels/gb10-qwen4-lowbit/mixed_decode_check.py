"""Audit mixed W3/P4 verification graphs, first-token timing and repeated inputs."""

import argparse
import json
from pathlib import Path
from statistics import median

import evidence as ev
import expert_cache_check as cache
import retrieval_check
import search_check

OUT = ev.OUT.parent / "mixed-decode"
PROFILES = ("expert4", "expert35")
ARMS = ("base", "unrolled")
SOURCES = cache.SOURCES | {
    "mixed_decode_run.py",
    "mixed_decode_check.py",
    "ranked_panel_run.py",
}


def sequence(i):
    # Reverse the starting arm for the second tag of the same question.
    a, b = ARMS if (i % 12 + i // 12) % 2 == 0 else ARMS[::-1]
    return a, b, b, a


def calls(counts, arm):
    ev.check(len(counts) == 80 and arm in ARMS, "Wrong graph plan")
    # The frozen policy prepares a ninth graph for a 16-token suffix.
    # It stays disabled on this workload, but must capture the old kernels.
    sides = [
        ("up" if i % 2 == 0 else "down") for i, n in enumerate(counts) if 0 < n < 256
    ]
    normal = ["mixed_" + side for side in sides]
    short = (
        ["mixed_unrolled_" + side for side in sides] if arm == "unrolled" else normal
    )
    return short * 8 + normal


def reference(folder, profile, git):
    refs = cache.model.references(folder, git)
    native = cache.target(refs, folder / "expert-widths", profile, git)
    stock = cache.stock(folder)
    ref = ev.read(folder / "expert-cache" / profile / "reload.json")
    cache.verify(ref, refs, profile, "reload", native, stock, git)
    ev.check(
        len(stock["samples"]) == len(ref["proof"]) == 24,
        "Expected two tags for 12 prompts",
    )
    return refs, native, stock, ref


def schedule(source, i):
    return ev.fingerprint(source["run"]["timed"][i]["events"])


def checks(proof, events):
    return {"proof": ev.fingerprint(proof), "schedule": ev.fingerprint(events)}


def validate_rows(rows, stock, ref):
    # Keep exactly two samples per arm and request. Check the whole raw proof
    # in the untimed execution. Timed calls also return IDs and cache metadata.
    total = []
    for i, (block, item, proof, ctrl) in enumerate(
        zip(rows, stock["samples"], ref["proof"], ref["run"]["timed"], strict=True)
    ):
        expected = checks(proof, ctrl["events"])
        ev.check(
            block["tag"] == item["tag"] == f"c1r{i // 12 + 1}n{i % 12}"
            and block["checked"] == {arm: expected for arm in ARMS},
            "Mismatched logits, answers, cache or draft trajectory",
        )
        for j, (row, arm) in enumerate(zip(block["runs"], sequence(i), strict=True)):
            cache.public.sample(row, proof, item)
            ev.check(
                row["arm"] == arm and row["schedule"] == expected["schedule"],
                "Changed arm or draft decisions",
            )
            total.append(
                {
                    **row,
                    "prompt": i % 12,
                    "index": i,
                    "pair": j // 2,
                    "order": "AB" if sequence(i)[(j // 2) * 2] == "base" else "BA",
                }
            )
    ev.check(len(total) == 96, "Incomplete public requests")
    return total


def clocks(group):
    n = sum(r["tokens"] for r in group)
    overall = sum(r["total_ns"] for r in group)
    decode = sum(r["last_ns"] - r["first_ns"] for r in group)
    return {
        "requests": len(group),
        "tokens": n,
        "total_ns": overall,
        "decode_ns": decode,
        "all_tok_s": 1e9 * n / overall,
        "decode_tok_s": 1e9 * (n - len(group)) / decode,
        "first_med_ms": median(r["first_ns"] for r in group) / 1e6,
    }


def timing(rows):
    result = {a: clocks([v for v in rows if v["arm"] == a]) for a in ARMS}
    ev.check(
        result["base"]["tokens"] == result["unrolled"]["tokens"],
        "Different token totals",
    )
    for label in ("all_tok_s", "decode_tok_s"):
        result[label] = 100 * (result["unrolled"][label] / result["base"][label] - 1)
    return result


def comparison(rows):
    whole = timing(rows)
    pairs = [
        timing([r for r in rows if r["index"] == i and r["pair"] == j])
        for i in range(24)
        for j in (0, 1)
    ]
    by_order = {k: timing([r for r in rows if r["order"] == k]) for k in ("AB", "BA")}
    by_prompt = [timing([r for r in rows if r["prompt"] == i]) for i in range(12)]
    leave = [timing([r for r in rows if r["prompt"] != i]) for i in range(12)]
    summary = {}
    for k in ("all_tok_s", "decode_tok_s"):
        summary[k] = {
            "pair_wins": sum(t[k] > 0 for t in pairs),
            "pair_median": median(t[k] for t in pairs),
            "by_order": {o: u[k] for o, u in by_order.items()},
            "prompt_pct": [v[k] for v in by_prompt],
            "omit_prompt_pct": [v[k] for v in leave],
        }
    return {"combined": whole, "paired": summary}


def audit(d, profile, control, git):
    refs, native, stock, ref = control
    retrieval_check.provenance(d, ref, SOURCES, git, builds=search_check.BUILDS)
    counts = refs["plans"]["plans"][profile]["stats"]["p4_counts"]
    ev.check(
        d["profile"] == profile
        and d["reference"] == ref["verified"]
        and d["cache"] == ref["cache"]
        and d["restored"] == d["after"] == ref["restored"]
        and d["policy"] == ref["run"]["policy"]
        and d["layout"] == ref["run"]["model"]["layout"]
        and d["settings"] == ref["run"]["model"]["settings"]
        and d["prefill_bytes"] == ref["run"]["model"]["prefill_bytes"]
        and d["graphs"] == {arm: calls(counts, arm) for arm in ARMS}
        and d["short"] == {arm: ev.fingerprint(native["traces"]) for arm in ARMS}
        and len({v["kernel"]["commit"] for v in d["build"].values()}) == 1
        and type(d["peak"]) is int
        and d["peak"] > ref["prepared_bytes"],
        "Invalid full-model comparison",
    )
    rows = validate_rows(d["requests"], stock, ref)
    return {
        "verified": d["verified"],
        "probes": cache.public.validate_proof(ref["proof"], stock, False),
        "captured": len(d["graphs"]["unrolled"]),
        "peak": d["peak"],
        **comparison(rows),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", nargs="?", type=Path, default=OUT)
    p.add_argument("--inputs", type=Path, default=OUT.parent)
    p.add_argument("--write", action="store_true")
    p.add_argument("--git", action="store_true")
    a = p.parse_args()
    result = {}
    for profile in PROFILES:
        doc = ev.read(a.folder / (profile + ".json"))
        data = audit(doc, profile, reference(a.inputs, profile, a.git), a.git)
        result[profile] = data
        print(
            profile,
            data["captured"],
            data["probes"]["positions"],
            data["combined"]["all_tok_s"],
            data["combined"]["decode_tok_s"],
        )
    path = a.folder / "summary.json"
    text = json.dumps(result, sort_keys=True, allow_nan=False, indent=2) + "\n"
    if a.write:
        path.write_text(text)
    ev.check(path.read_text() == text, "Mismatched aggregate")


if __name__ == "__main__":
    main()
