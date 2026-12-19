"""Audit verified INT8 input and output panels on a single causal sequence."""

import argparse
import json
from functools import lru_cache
from pathlib import Path

import basalt_speed_check as baseline
import evidence as ev
import linked_prompts as local
import retrieval_check
import search_check

METHODS = ("series16", "periodic128", "panel32", "mixed32")
VOCAB = ("mixed32", "vocab32")
QSA = ("carry_quad", "pair_quad")
HEAD = ("pair_quad", "head128")
CARRY = ("vocab32", "carry32", "quad", "carry_quad")
LAYOUTS = ("vocab32", "interleaved", "quad")
CASES = ("struct", *local.TEXTS)
REPLAY = {
    m: m if m == "series16" else "periodic128"
    for m in (*METHODS, *LAYOUTS, "carry32", *QSA, "head128")
}
WIDTHS = (32, 64, 128)
ROOT = ev.OUT.parent / "linked-int8"
SOURCES = baseline.SOURCES | {
    "linked_prompts.py",
    "linked_int8_check.py",
    "linked_int8_run.py",
    "vector_draft_run.py",
}
INPUTS = {
    "csv": {
        "length": 87,
        "input": "3b5ba330250ca9ef6373e99d90ccecd8a5ee6539b88fa24737213067fc2f3414",
        "text": "5ebc084b65499f8ea52c0b3cede0227090f6f9e8ac535cbb4c4b41204a764604",
    },
    "series": {
        "length": 76,
        "input": "3708be0e08fd1ce714f29578aee996a9390abc5a60b5a1c8f3702e46ab9b4a5e",
        "text": "4c1fdc2b0e81dc7e2009696c429ef01fad8423803475f5e09c0d0a1f41d8ef18",
    },
    "korean": {
        "length": 102,
        "input": "0b5af194c1423a32954926399596a12d660a5bfd364781f253c50e260002eb42",
        "text": "c2f59576f154702cd17c60280b8170c16686fe75d0ea2e5c973fcc68569b95fc",
    },
}


def method_set(vocab, layouts, carry=False, qsa=False, head=False):
    ev.check(sum((vocab, layouts, carry, qsa, head)) <= 1, "Choose a single comparison")
    if head:
        return HEAD
    if qsa:
        return QSA
    if carry:
        return CARRY
    return LAYOUTS if layouts else VOCAB if vocab else METHODS


def arguments(p):
    group = p.add_mutually_exclusive_group()
    group.add_argument("--vocab", action="store_true")
    group.add_argument("--head", action="store_true")
    group.add_argument("--qsa", action="store_true")
    group.add_argument("--carry", action="store_true")
    group.add_argument("--layouts", action="store_true")


def config(vocab=False, layouts=False, carry=False, qsa=False, head=False):
    methods = method_set(vocab, layouts, carry, qsa, head)
    return {
        "base": baseline.policy(),
        "anchor": "struct",
        "tasks": INPUTS,
        "limit": local.LIMIT,
        "modes": list(methods),
        "widths": list(WIDTHS),
        **({"paired_limit": 6144} if qsa or head else {}),
        "order": list(methods + methods[::-1]),
    }


def calls(name):
    if name == "head128":
        test = calls("pair_quad")
        del test["128"]["vocab4_d32"]
        test["128"]["vocab4_d128"] = 1
        return test
    if name == "pair_quad":
        test = calls("carry_quad")
        for width in WIDTHS:
            test[str(width)]["paired_qsa"] = width // 16 * 10
        return test
    if name in ("carry32", "carry_quad"):
        test = calls("quad" if name == "carry_quad" else "vocab32")
        for width in WIDTHS:
            test[str(width)]["carry16"] = 30 * (width // 16 - 1)
        return test
    if name in LAYOUTS[1:]:
        test = calls("vocab32")
        quad = name == "quad"
        test["128"] = {
            ("panel_i8_query_2048_128" if quad else "panel_i8_mixed_2048_128"): 10,
            ("z_panel_i8_quad_2048_128" if quad else "z_panel_i8_mixed_2048_128"): 30,
            ("panel_i8_quad_4096_128" if quad else "panel_i8_mixed_4096_128"): 40,
            "vocab4_d32": 4,
        }
        return test
    if name not in (*METHODS[2:], "vocab32"):
        return {}
    tag = "panel_i8_" + ("mixed_" if name in VOCAB else "")
    return {
        str(width): {
            tag + "2048_32": 10 * width // 32,
            "z_" + tag + "2048_32": 30 * width // 32,
            tag + "4096_32": 40 * width // 32,
            **({"vocab4_d32": width // 32} if name == "vocab32" else {}),
        }
        for width in WIDTHS
    }


def limit(k):
    return baseline.bench.LIMITS[k] if k == "struct" else local.LIMIT


@lru_cache(maxsize=2)
def control(folder, git):
    source = folder / "basalt-speed"
    ref = ev.read(source / "scalar.json")
    mtp = ev.read(source / "mtp.json")
    baseline.report(ref, mtp, folder, git)
    return ref, mtp


def check_work(k, v, anchor):
    if k == "struct":
        ev.check(v == anchor["proof"][k], "Changed public proof")
        return baseline.work(k, v)
    n = v["tokens"]
    ev.check(
        2 <= n <= limit(k)
        and type(n) is int
        and type(v["eos"]) is bool
        and (v["eos"] or n == limit(k)),
        "Wrong stop",
    )
    ev.sha(v["output"])
    ev.sha(v["logits"])
    return ev.cache_size(v["cache"], INPUTS[k]["length"] + n - 1)


def timing(row, n):
    start, end, wall = (row[k] for k in ("first_ns", "last_ns", "total_ns"))
    ev.check(
        all(type(t) is int for t in (start, end, wall)) and 0 < start < end <= wall,
        "Wrong clock",
    )
    return {
        "first_ms": start / 1e6,
        "decode_tps": (n - 1) * 1e9 / (wall - start),
        "wall_tps": n * 1e9 / wall,
        "ms": wall / 1e6,
    }


def replay(
    data,
    proof,
    prior,
    *,
    vocab=False,
    layouts=False,
    carry=False,
    qsa=False,
    head=False,
):
    methods = method_set(vocab, layouts, carry, qsa, head)
    prior_history = {}
    summary = {}
    ev.check(set(data) == set(methods), "Wrong method")
    for name in methods:
        row = data[name]
        ev.check(
            row["capture"] == calls(name) and set(row["events"]) == set(CASES),
            "Missing attention capture",
        )
        for k in CASES:
            record = row["events"][k]
            ev.check(
                record["proof"] == ev.fingerprint(proof[k]), "Missing causal proof"
            )
            events = record["events"]
            baseline.events(events, REPLAY[name], proof[k]["tokens"])
            key = (REPLAY[name], k)
            ev.check(
                prior_history.setdefault(key, events) == events,
                "Changed proposal sequence",
            )
            if k == "struct":
                saved = prior["verified_cases"][REPLAY[name]][k]
                ev.check(
                    all(
                        saved[x] == events[x] for x in ("history", "periodic", "widths")
                    ),
                    "Different Basalt schedule",
                )
            large = [
                (int(w), *v) for w, v in events["widths"].items() if int(w) in WIDTHS
            ]
            summary.setdefault(name, {})[k] = {
                "linked": sum(n for w, n, t in large),
                "linked_accepted": sum(t for w, n, t in large),
                "panels": sum(n * w // 32 for w, n, t in large),
            }
            if name in HEAD:
                start = (
                    baseline.bench.LENGTHS["struct"]
                    if k == "struct"
                    else INPUTS[k]["length"]
                )
                summary[name][k].update(
                    routes(
                        record["route"],
                        events,
                        start,
                        proof[k]["tokens"],
                        cross=k == "struct",
                    )
                )
    ev.check(
        any(row["linked"] for row in summary[methods[-1]].values()),
        "Linked panels never ran",
    )
    return summary


@lru_cache(maxsize=2)
def previous(inputs, git):
    d = ev.read(inputs / "linked-int8" / "pair.json")
    report(d, inputs, git)
    return d


@lru_cache(maxsize=2)
def previous_vocab(inputs, git):
    data = ev.read(inputs / "linked-vocab" / "pair.json")
    report(data, inputs, git, vocab=True)
    return data


@lru_cache(maxsize=2)
def previous_layouts(inputs, git):
    data = ev.read(inputs / "linked-layouts" / "pair.json")
    report(data, inputs, git, layouts=True)
    return data


def routes(route, events, start, n, *, cross=False):
    """Reconstruct the host choice from the already published draft schedule."""
    h, cycles, path = route["history"], route["cycles"], route["paired"]
    ev.check(
        type(h) is list
        and type(cycles) is list
        and type(path) is list
        and all(type(i) is int for i in cycles + path)
        and ev.fingerprint([h, cycles]) == events["history"]
        and len(cycles) == events["periodic"],
        "Different verifier history",
    )
    pos = start
    expected = []
    widths = {}
    visits = 0
    for i, row in enumerate(h):
        proposed, checked, accepted, copied = row
        ev.check(
            all(type(v) is int for v in row)
            and 0 <= accepted <= checked <= proposed
            and 0 <= copied < checked,
            "Invalid width",
        )
        w = checked + 1
        if w in WIDTHS and pos + w <= 6144:
            expected.append(i)
            visits += w // 16 * 10
        count = widths.setdefault(str(w), [0, 0])
        count[0] += 1
        count[1] += accepted + 1
        pos += accepted + 1
    large = sum(k[0] for w, k in widths.items() if int(w) in WIDTHS)
    ev.check(
        widths == events["widths"]
        and pos - start in (n - 2, n - 1)
        and expected == path
        and path
        and (len(path) < large if cross else len(path) == large),
        "Wrong paired attention boundary",
    )
    return {"paired": len(path), "original": large - len(path), "pairs_calls": visits}


@lru_cache(maxsize=2)
def previous_carry(inputs, git):
    d = ev.read(inputs / "linked-carry" / "pair.json")
    report(d, inputs, git, carry=True)
    return d


@lru_cache(None)
def previous_qsa(inputs, git):
    d = ev.read(inputs / "linked-qsa" / "pair.json")
    report(d, inputs, git, qsa=True)
    return d


def report(
    d, inputs, git, *, vocab=False, layouts=False, carry=False, qsa=False, head=False
):
    methods = method_set(vocab, layouts, carry, qsa, head)
    if head:
        old = previous_qsa(inputs, git)
        ev.check(
            d["head_control"] == old["verified"]
            and d["proof"] == old["proof"]
            and d["methods"]["pair_quad"] == old["methods"]["pair_quad"],
            "Changed paired attention control",
        )
    if qsa:
        old = previous_carry(inputs, git)
        ev.check(
            d["qsa_control"] == old["verified"]
            and d["proof"] == old["proof"]
            and d["methods"]["carry_quad"] == old["methods"]["carry_quad"],
            "Changed single-query control",
        )
    if layouts or carry:
        old = previous_vocab(inputs, git)
        ev.check(
            d["carry_control" if carry else "layout_control"] == old["verified"]
            and old["proof"] == d["proof"]
            and d["methods"]["vocab32"] == old["methods"]["vocab32"],
            "Changed full vocabulary baseline",
        )
    if carry:
        layouts_data = previous_layouts(inputs, git)
        ev.check(
            d["quad_control"] == layouts_data["verified"]
            and d["proof"] == layouts_data["proof"]
            and d["methods"]["quad"] == layouts_data["methods"]["quad"],
            "Changed 128-row baseline",
        )
    if vocab:
        refdata = previous(inputs, git)
        ev.check(
            d["vocab_control"] == refdata["verified"]
            and d["proof"] == refdata["proof"]
            and d["methods"]["mixed32"] == refdata["methods"]["mixed32"],
            "Changed linked baseline",
        )
    ref, source, _ = baseline.quality.target(inputs, baseline.PROFILE, git)
    anchor, prior = control(inputs, git)
    retrieval_check.provenance(d, ref, SOURCES, git, builds=search_check.BUILDS)
    ev.check(
        d["config"] == config(vocab, layouts, carry, qsa, head)
        and d["source"] == source
        and d["anchor"] == prior["verified"]
        and 0 < d["peak"] < 100 * 2**30
        and len({x["kernel"]["commit"] for x in d["build"].values()}) == 1,
        "Wrong configuration or build",
    )
    gold = d["proof"]
    ev.check(gold.keys() == set(CASES), "Missing prompt")
    cache = sum(check_work(k, v, anchor) for k, v in gold.items())
    n = sum(v["tokens"] for v in gold.values())
    events = replay(
        d["methods"],
        gold,
        prior,
        vocab=vocab,
        layouts=layouts,
        carry=carry,
        qsa=qsa,
        head=head,
    )
    stats = {m: {k: [] for k in CASES} for m in methods}
    for j, (entry, method) in enumerate(
        zip(d["trials"], config(vocab, layouts, carry, qsa, head)["order"], strict=True)
    ):
        ev.check(entry["mode"] == method, "Unbalanced order")
        for row, k in zip(
            entry["runs"], CASES if j < len(methods) else CASES[::-1], strict=True
        ):
            p = gold[k]
            ev.check(
                row["case"] == k
                and row["output"] == p["output"]
                and row["cache"] == ev.fingerprint(p["cache"])
                and row["events"] == d["methods"][method]["events"][k]["events"]
                and (
                    not (qsa or head)
                    or ev.fingerprint(row["paired"])
                    == ev.fingerprint(
                        d["methods"][method]["events"][k]
                        .get("route", {})
                        .get("paired", [])
                    )
                ),
                "Timed work changed",
            )
            stats[method][k].append(timing(row, p["tokens"]))
    totals = {}
    for method in methods:
        times = stats[method]
        totals[method] = {}
        for rows in (CASES, CASES[1:]):
            tokens = sum(gold[k]["tokens"] for k in rows)
            wall = sum(sum(q["ms"] for q in times[k]) for k in rows) / 2
            post = wall - sum(sum(q["first_ms"] for q in times[k]) for k in rows) / 2
            totals[method]["all" if rows == CASES else "local"] = {
                "ms": wall,
                "wall_tps": tokens * 1000 / wall,
                "decode_tps": (tokens - len(rows)) * 1000 / post,
            }
    return {
        "tokens": n,
        "logits": ev.V * n,
        "cache": cache,
        "usage": events,
        "samples": stats,
        "totals": totals,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?")
    arguments(p)
    p.add_argument("--inputs", type=Path, default=ROOT.parent)
    p.add_argument("--write", action="store_true")
    p.add_argument("--git", action="store_true")
    a = p.parse_args()
    a.folder = a.folder or (
        ROOT.parent / "linked-head"
        if a.head
        else ROOT.parent / "linked-qsa"
        if a.qsa
        else ROOT.parent / "linked-carry"
        if a.carry
        else ROOT.parent / "linked-layouts"
        if a.layouts
        else ROOT.parent / "linked-vocab"
        if a.vocab
        else ROOT
    )
    result = report(
        ev.read(a.folder / "pair.json"),
        a.inputs,
        a.git,
        vocab=a.vocab,
        layouts=a.layouts,
        carry=a.carry,
        qsa=a.qsa,
        head=a.head,
    )
    dst = a.folder / "summary.json"
    if a.write:
        dst.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    ev.check(ev.read(dst) == result, "Changed summary")
    print(result["tokens"], result["totals"])


if __name__ == "__main__":
    main()
