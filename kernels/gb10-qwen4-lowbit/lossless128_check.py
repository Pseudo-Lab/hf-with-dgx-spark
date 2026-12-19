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


# ABCCBA isolates the warp count from the arithmetic and the reduction.
WIDE = ("old8", "old2", "exchange2")
ARMS["exchange"] = tuple((name, 8) for name in WIDE)
CHANGES = SOURCES | {"predicated_check.py"}
PROMPTS = {"plain8": 8, "join8": 8, "join16": 16}
ARMS["admit"] = tuple((name, 8) for name in PROMPTS)
RETAIN = CHANGES | {
    "torch-ext/gb10_qwen4_lowbit/" + p + ".py"
    for p in ("prefill_join", "prefill_group", "prefill_cut", "batch")
}
ADMIT = "b512e1071184219e9a83826b12c87bef8dbd5ba71e29373d7881bebd9b3976fb"
EVENTS = ("prompt_projection", "prompt_qkv_z", "prompt_cut")


def sources(mode):
    return RETAIN if mode == "admit" else CHANGES if mode == "exchange" else SOURCES


def admissions(row, gold):
    width = PROMPTS[row["head"]]
    lengths = [item["prompt"] for item in gold]
    groups = original.prefill.calls(lengths, width)
    ev.check(
        min(groups) >= 2
        and min(lengths) >= 33
        and max(lengths) <= 512
        and row["groups"] == groups,
        "Unexpected prefill groups",
    )
    n = len(groups) if row["head"] != "plain8" else 0
    ev.check(
        row["joined"] == dict(zip(EVENTS, (n * 40, n * 30, n * 30), strict=True)),
        "Incorrect BF16 projection coverage",
    )
    return len(groups)


PREVIOUS = "86644da098ceed35127c8e1b4ec11e65704f6f3a"
BEFORE = "9529b78fc019e54af1c8a5c296a3af10ea1113aefe6e358fe4af288c32013ced"
AFTER = "2fde6bda56c39a877068b8635822dd6194fc929f2393edffbf722dc492a7da56"
FIXTURE = {
    "raw": "a29b3d574cd7253a4c0dee370b69f27ce6cfbed69bc537c6680423ed0e4d54e3",
    "reference": "e619c0f06b64c7041d44705b9ccadfd1a6b6c7199caa6976e3b703752268190c",
    "input": "6232cc70ee2cb5e2e4858fb6485444d959e6d2757e3a82883e44ddff3f75b2b6",
}


def micro(data):
    from statistics import median

    ev.check(
        data["fixture"] == FIXTURE and data["elements"] == 64 * ev.V,
        "Different input or full matrix",
    )
    groups = {k: [] for k in WIDE}
    for tag in WIDE:
        ev.check(
            data["outputs"][tag] == FIXTURE["reference"]
            and data["grids"][tag] == grid(tag)[:2],
            "Wrong full vocabulary score or occupancy",
        )
    for (tag, t), key in zip(data["events"], (WIDE + WIDE[::-1]) * 6, strict=True):
        ev.check(tag == key and type(t) is int and t > 0, "Changed comparison order")
        groups[key].append(t)
    return {k: median(series) / 1e6 for k, series in groups.items()}


def validate_exchange(data, git):
    import predicated_check as source

    ev.check(
        data["ptx"] == [BEFORE, AFTER] and data["previous"] == PREVIOUS,
        "Different lossless PTX comparison",
    )
    if git:
        source.ptx(PREVIOUS, BEFORE)
        source.ptx(data["build"][ev.HERE.name]["kernel"]["commit"], AFTER)
    return micro(data["projection"])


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


def grid(head, *, current=False):
    if head in PROMPTS or head in ("old2", "exchange2") or (head == "d32" and current):
        return [["vocab12_d32", 320, 97, 64]] * 4
    if head == "shortlist":
        return []
    if head in ("d32", "old8"):
        return [["vocab12_d32", 80, 97, 256]] * 4
    return [["project12_k2048_d16", 62080, 1, 64]] * 8


def audit_graph(row, head, period):
    modern = "vocab_ptx" in row
    if head in WIDE:
        expected = BEFORE if head.startswith("old") else AFTER
        ev.check(row.get("vocab_ptx") == [expected] * 4, "Incorrect projection module")
    elif head in PROMPTS:
        ev.check(
            row.get("vocab_ptx") == [ADMIT] * 4, "Unexpected BF16 batch code object"
        )
    elif modern:
        ev.check(
            row["vocab_ptx"]
            in ([sha] * len(grid(head, current=True)) for sha in (AFTER, ADMIT)),
            "Unexpected current module",
        )
    delta = (
        {}
        if not period
        else {("batch_delta16" if period == 4 else "batch_delta16_l8"): N // 8 * 30}
    )
    extra = 0 if not period else 4 + (period - 1) * N * 30 * 32 * 260 * 4
    ev.check(
        row["head"] == head
        and row["period"] == period
        and row["vocab_grid"] == grid(head, current=modern)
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
    plans = (
        admissions(row, gold)
        if head in PROMPTS
        else sum(n > 1 for n in original.prefill.calls([x["prompt"] for x in gold], 8))
    )
    ev.check(
        row["step"] == i
        and row["proof"] == ev.fingerprint(gold)
        and type(row["screened"]) is int
        and row["screened"] == ((COUNT - 1) * N if head == "shortlist" else 0)
        and type(row["setup_ns"]) is int
        and row["setup_ns"] > 0
        and 0 < row["allocated"] <= row["reserved"]
        and row["plans"] == 40 * plans,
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
    retrieval_check.provenance(
        data,
        target,
        sources(mode),
        git,
        builds=search_check.BUILDS,
    )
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
    if mode == "admit" and git:
        import predicated_check

        predicated_check.ptx(data["build"][ev.HERE.name]["kernel"]["commit"], ADMIT)
    scores = summarize(mode, data["runs"])
    if mode == "exchange":
        scores["projection_ms"] = validate_exchange(data, git)
    return scores


def main():
    p = argparse.ArgumentParser(description=__doc__)
    options(p)
    p.add_argument("folder", nargs="?", type=Path)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--exchange", action="store_true")
    group.add_argument("--admit", action="store_true")
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    if a.folder is None:
        a.folder = (
            OUT.parent / "lossless-admit"
            if a.admit
            else (OUT.parent / "lossless-exchange")
            if a.exchange
            else OUT
        )
    labels = (
        ("admit",) if a.admit else ("exchange",) if a.exchange else ("full", "screen")
    )
    data = {k: ev.read(a.folder / (k + ".json")) for k in labels}
    refs = inputs(a)
    scores = {k: audit(d, k, refs, a.git) for k, d in data.items()}
    if not a.exchange and not a.admit:
        ev.check(data["screen"]["build"] == data["full"]["build"], "Mixed builds")
    path = a.folder / "summary.json"
    if a.write:
        path.write_text(json.dumps(scores, indent=2, allow_nan=False) + "\n")
    ev.check(ev.read(path) == scores, "Stale lossless summary")
    print(scores)


if __name__ == "__main__":
    main()
