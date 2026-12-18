"""Compare full lossless logits and exact greedy screening on the same 128 prompts."""

import argparse
import json
from pathlib import Path

import batch128_check as original
import evidence as ev
import retrieval_check
import search_check

OUT = original.OUT.parent / "lossless128"
SOURCES = original.SOURCES | {
    "lossless128_check.py",
    "lossless128_run.py",
    "dash_run.py",
}
N = original.N
COUNT = original.batch.COUNT
ARMS = {
    "full": (("d16", 0), ("d32", 0), ("d32", 8)),
    "screen": (("shortlist", 0), ("shortlist", 4), ("shortlist", 8)),
}


def order(mode):
    a = ARMS[mode]
    return a + a[::-1]


def options(p):
    p.add_argument("--records", type=Path, default=ev.OUT)
    p.add_argument("--holdout", type=Path, default=ev.OUT.parent / "holdout")
    p.add_argument("--many", type=Path, default=ev.OUT.parent / "many")
    p.add_argument("--prior", type=Path, default=original.OUT)


def inputs(a):
    base, target, answers = original.many.controls(a.records, a.holdout, a.git)
    old = ev.read(a.many / "reference.json")
    new = ev.read(a.prior / "reference.json")
    original.reference(old, new, base, answers, a.git)
    return (
        target,
        answers,
        [old["verified"], new["verified"]],
        old["fixed"] + new["fixed"],
    )


def settings(mode):
    return {
        "router": True,
        "capacity": 2048,
        "accelerated": True,
        "rust_delta": True,
        "rust_gate_kv": True,
        "retain_prefill": True,
        "screen_head": mode == "screen",
        "screen_bits": 4 if mode == "screen" else 5,
    }


def grid(head):
    if head == "shortlist":
        return []
    if head == "d32":
        return [["vocab12_d32", 80, 97, 256]] * 4
    return [["project12_k2048_d16", 62080, 1, 64]] * 8


def audit_graph(row, head, period):
    delta = (
        {}
        if not period
        else {("batch_delta16" if period == 4 else "batch_delta16_l8"): N // 8 * 30}
    )
    extra = 0 if not period else 4 + (period - 1) * N * 30 * 32 * 260 * 4
    ev.check(
        row["head"] == head
        and row["period"] == period
        and row["vocab_grid"] == grid(head)
        and row["delta_grid"] == delta
        and row["pending"] == extra
        and row["experts"] == ["capture_tiled_up", "capture_tiled_down"] * 40
        and row["mixers"] == ["mixer_down128", "mixer_up64"] * 81
        and row["panels"] == (["panel_joint"] * 12 + ["panel_query"] * 4) * 10,
        "Unexpected lossless projection, state or attention graph",
    )


def requests(step):
    return list(range(N)) if step < 3 else list(reversed(range(N)))


def trial(row, head, period, i, fixed):
    audit_graph(row, head, period)
    ids = requests(i)
    gold = [fixed[k] for k in ids]
    original.batch.validate_groups([row["timed"]], fixed, [ids])
    ev.check(
        row["step"] == i
        and row["proof"] == ev.fingerprint(gold)
        and type(row["screened"]) is int
        and row["screened"] == ((COUNT - 1) * N if head == "shortlist" else 0)
        and type(row["setup_ns"]) is int
        and row["setup_ns"] > 0
        and 0 < row["allocated"] <= row["reserved"]
        and row["plans"]
        == 40
        * sum(n > 1 for n in original.prefill.calls([x["prompt"] for x in gold], 8)),
        "Changed prompt groups, native proof or timed screen",
    )


def summarize(mode, rows):
    table = {}
    for i, (head, period) in enumerate(ARMS[mode]):
        name = head + "-p" + str(period)
        pair = rows[i], rows[-1 - i]
        total = [x["timed"]["total_ms"] for x in pair]
        decode = [x["timed"]["decode_ms"] for x in pair]
        table[name] = {
            "total_ms": total,
            "decode_ms": decode,
            "first_s": sum(x["timed"]["ttft_ms"] for x in pair) / 2000,
            "setup_s": sum(x["setup_ns"] for x in pair) / 2e9,
            "total_tps": 2000 * N * COUNT / sum(total),
            "decode_tps": 2000 * N * (COUNT - 1) / sum(decode),
            "peak": max(x["reserved"] for x in pair),
        }
    keys = list(table)
    comparisons = {}
    for a, b in ((0, 1), (0, 2), (1, 2)):
        x, y = table[keys[a]], table[keys[b]]
        comparisons[keys[a] + "/" + keys[b]] = {
            "total": sum(x["total_ms"]) / sum(y["total_ms"]),
            "decode": sum(x["decode_ms"]) / sum(y["decode_ms"]),
            "pairs": [t / u for t, u in zip(x["total_ms"], y["total_ms"], strict=True)],
            "decode_pairs": [
                t / u for t, u in zip(x["decode_ms"], y["decode_ms"], strict=True)
            ],
        }
    return {
        "runs": table,
        "ratios": comparisons,
        "tokens_per_pass": N * COUNT,
        "full_logits": len(rows) * N * COUNT * ev.V,
    }


def audit(data, mode, inputs, git):
    target, answers, refs, fixed = inputs
    retrieval_check.provenance(data, target, SOURCES, git, builds=search_check.BUILDS)
    ev.check(
        data["profile"] == target["profile"] == "lossless-plus"
        and data["references"] == refs
        and data["traces"] == ev.fingerprint(target["traces"])
        and data["answers"] == answers["verified"]
        and data["mode"] == mode
        and data["settings"] == settings(mode)
        and data["mapped_grams"] is True
        and data["screen_bytes"]
        == (original.many.expert.GROUPED_INDEX if mode == "screen" else 0)
        and len({z["kernel"]["commit"] for z in data["build"].values()}) == 1,
        "Changed cache, settings, serial reference or capture",
    )
    for i, (row, (head, period)) in enumerate(
        zip(data["runs"], order(mode), strict=True)
    ):
        trial(row, head, period, i, fixed)
    return summarize(mode, data["runs"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    options(p)
    p.add_argument("folder", nargs="?", type=Path, default=OUT)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    data = {k: ev.read(a.folder / (k + ".json")) for k in ARMS}
    refs = inputs(a)
    scores = {k: audit(d, k, refs, a.git) for k, d in data.items()}
    ev.check(data["screen"]["build"] == data["full"]["build"], "Mixed builds")
    path = a.folder / "summary.json"
    if a.write:
        path.write_text(json.dumps(scores, indent=2, allow_nan=False) + "\n")
    ev.check(ev.read(path) == scores, "Stale lossless summary")
    print(scores)


if __name__ == "__main__":
    main()
