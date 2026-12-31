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
EXPERTS = ("head128", "compact", "vector", "column")
SHARED = ("column", "shared", "reuse", "head_shared")
INDEXED = ("pair_quad", "column32", "pointer", "column", "shared", "reuse")
ROWS = ("shared", "rope", "fused", "compact_fused", "bands")
PHASES = {
    "int8": METHODS,
    "vocab": VOCAB,
    "layouts": LAYOUTS,
    "carry": CARRY,
    "qsa": QSA,
    "head": HEAD,
    "experts": EXPERTS,
    "shared": SHARED,
    "indexed": INDEXED,
    "rows": ROWS,
}
PAIRED = ("pair_quad", *EXPERTS, *SHARED[1:], "column32", "pointer", *ROWS[1:])
QUAD = ("carry_quad", *PAIRED)
REPLAY = {
    m: m if m == "series16" else "periodic128"
    for methods in PHASES.values()
    for m in methods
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


def sources(phase):
    if phase == "rows":
        return sources("shared") | {
            "src/rows.rs",
            "src/residual.rs",
            "torch-ext/gb10_qwen4_lowbit/row_norm.py",
            "torch-ext/gb10_qwen4_lowbit/stream.py",
            "torch-ext/gb10_qwen4_lowbit/preflight.py",
        }
    if phase == "indexed":
        return sources("shared") | {
            "src/rows.rs",
            "indexed_head_run.py",
            "indexed_head_check.py",
            "torch-ext/gb10_qwen4_lowbit/device.ptx",
        }
    if phase != "shared":
        return SOURCES
    return SOURCES | {
        "src/gate_kv.rs",
        "src/shared_down.rs",
        "src/tile_vectors.rs",
        "src/w3.rs",
        *{
            "torch-ext/gb10_qwen4_lowbit/" + name + ".py"
            for name in (
                "target",
                "shared_panel",
                "gate_kv",
                "shared_down",
                "front",
                "moe",
                "pairs",
                "w3",
                "bf16_panel",
            )
        },
    }


def method_set(phase):
    ev.check(type(phase) is str and phase in PHASES, "Choose a single comparison")
    return PHASES[phase]


def arguments(p):
    group = p.add_mutually_exclusive_group()
    for phase in PHASES:
        if phase != "int8":
            group.add_argument(
                "--" + phase, dest="phase", action="store_const", const=phase
            )
    p.set_defaults(phase="int8")


def config(phase="int8"):
    methods = method_set(phase)
    return {
        "base": baseline.policy(),
        "anchor": "struct",
        "tasks": INPUTS,
        "limit": local.LIMIT,
        "modes": list(methods),
        "widths": list(WIDTHS),
        **(
            {"paired_limit": 6144}
            if phase in ("head", "qsa", "experts", "shared", "indexed", "rows")
            else {}
        ),
        **(
            {"qsa_bands": [2560, 5632, 9216], "reuse_preflight": True}
            if phase == "rows"
            else {}
        ),
        "order": list(methods + methods[::-1]),
    }


def calls(name):
    if name in ROWS[1:]:
        test = calls("shared")
        for width in WIDTHS:
            row = test[str(width)]
            row["linked_positions"] = 1
            if name != "rope":
                row["linked_norm"] = 79
            if name in ("compact_fused", "bands"):
                row["compact_qsa"] = 10 * (width // 16)
        if name == "bands":
            test["128"].update(band8=80, band4=80)
        return test
    if name in ("pointer", "column32"):
        test = calls("column")
        if name == "column32":
            del test["128"]["vocab4_d128"]
            test["128"]["vocab4_d32"] = 4
        return test
    if name in SHARED[1:]:
        test = calls("head128" if name == "head_shared" else "column")
        for width in WIDTHS:
            row = test[str(width)]
            row.update(linked_gate=40, linked_down=40)
            if width == 128 and name == "reuse":
                row["w3_reuse_tiles_up"] = row.pop("w3_column_tiles_up")
        return test
    if name in EXPERTS[1:]:
        test = calls("head128")
        for width in WIDTHS:
            row = test[str(width)]
            if width > 32:
                row["compact_tiles"] = 40
            if name != "compact":
                row["gather_tile_vectors"] = 40
            key = "w3" if name == "compact" else "w3_" + name
            for part in ("up", "down"):
                row[key + "_tiles_" + part] = 40
        return test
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
    phase="int8",
):
    methods = method_set(phase)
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
            if name in PAIRED:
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
                        bands=name == "bands",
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
    report(data, inputs, git, phase="vocab")
    return data


@lru_cache(maxsize=2)
def previous_layouts(inputs, git):
    data = ev.read(inputs / "linked-layouts" / "pair.json")
    report(data, inputs, git, phase="layouts")
    return data


def routes(route, events, start, n, *, cross=False, bands=False):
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
    groups = []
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
        end = pos + w
        if bands and w == 128:
            groups.append(
                [
                    i,
                    pos,
                    16
                    if end <= 2560
                    else 8
                    if end <= 5632
                    else 4
                    if end <= 9216
                    else 2,
                ]
            )
        if w in WIDTHS and end <= (2560 if bands and w == 128 else 6144):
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
        and (
            (bands and ev.fingerprint(route["groups"]) == ev.fingerprint(groups))
            or (not bands and "groups" not in route)
        )
        and path
        and (len(path) < large if cross else len(path) == large),
        "Wrong paired attention boundary",
    )
    result = {"paired": len(path), "original": large - len(path), "pairs_calls": visits}
    if bands:
        counts = {str(i): sum(x[2] == i for x in groups) for i in (16, 8, 4, 2)}
        result["original"] -= counts["8"] + counts["4"]
        result["groups128"] = counts
    return result


@lru_cache(maxsize=2)
def previous_carry(inputs, git):
    d = ev.read(inputs / "linked-carry" / "pair.json")
    report(d, inputs, git, phase="carry")
    return d


@lru_cache(None)
def previous_qsa(inputs, git):
    d = ev.read(inputs / "linked-qsa" / "pair.json")
    report(d, inputs, git, phase="qsa")
    return d


@lru_cache(None)
def previous_head(inputs, git):
    d = ev.read(inputs / "linked-head" / "pair.json")
    report(d, inputs, git, phase="head")
    return d


@lru_cache(None)
def previous_experts(inputs, git):
    d = ev.read(inputs / "linked-experts" / "pair.json")
    report(d, inputs, git, phase="experts")
    return d


@lru_cache(None)
def previous_indexed(inputs, git):
    old = ev.read(inputs / "linked-indexed" / "pair.json")
    report(old, inputs, git, phase="indexed")
    return old


def report(
    d,
    inputs,
    git,
    *,
    phase="int8",
):
    methods = method_set(phase)
    if phase == "rows":
        old = previous_indexed(inputs, git)
        ev.check(
            d["indexed_control"] == old["verified"]
            and d["proof"] == old["proof"]
            and d["methods"]["shared"] == old["methods"]["shared"],
            "Changed shared W3 baseline",
        )
    if phase == "indexed":
        import indexed_head_check as head

        old = previous_experts(inputs, git)
        qsa = previous_qsa(inputs, git)
        ev.check(
            d["pointer_control"] == old["verified"]
            and d["proof"] == old["proof"] == qsa["proof"]
            and d["methods"]["pointer"] == old["methods"]["column"]
            and d["methods"]["pair_quad"] == qsa["methods"]["pair_quad"]
            and d["previous_ptx"] == head.OLD_HASH
            and d["sources"][head.PTX] == head.NEW_HASH,
            "Changed W3 projection controls",
        )
        if git:
            head.previous()
    if phase == "shared":
        old = previous_experts(inputs, git)
        ev.check(
            d["shared_control"] == old["verified"]
            and d["proof"] == old["proof"]
            and d["methods"]["column"] == old["methods"]["column"],
            "Changed W3 column baseline",
        )
    if phase == "experts":
        old = previous_head(inputs, git)
        ev.check(
            d["experts_control"] == old["verified"]
            and d["proof"] == old["proof"]
            and d["methods"]["head128"] == old["methods"]["head128"],
            "Changed linked head control",
        )
    if phase == "head":
        old = previous_qsa(inputs, git)
        ev.check(
            d["head_control"] == old["verified"]
            and d["proof"] == old["proof"]
            and d["methods"]["pair_quad"] == old["methods"]["pair_quad"],
            "Changed paired attention control",
        )
    if phase == "qsa":
        old = previous_carry(inputs, git)
        ev.check(
            d["qsa_control"] == old["verified"]
            and d["proof"] == old["proof"]
            and d["methods"]["carry_quad"] == old["methods"]["carry_quad"],
            "Changed single-query control",
        )
    if phase in ("layouts", "carry"):
        old = previous_vocab(inputs, git)
        ev.check(
            d["carry_control" if phase == "carry" else "layout_control"]
            == old["verified"]
            and old["proof"] == d["proof"]
            and d["methods"]["vocab32"] == old["methods"]["vocab32"],
            "Changed full vocabulary baseline",
        )
    if phase == "carry":
        layouts_data = previous_layouts(inputs, git)
        ev.check(
            d["quad_control"] == layouts_data["verified"]
            and d["proof"] == layouts_data["proof"]
            and d["methods"]["quad"] == layouts_data["methods"]["quad"],
            "Changed 128-row baseline",
        )
    if phase == "vocab":
        refdata = previous(inputs, git)
        ev.check(
            d["vocab_control"] == refdata["verified"]
            and d["proof"] == refdata["proof"]
            and d["methods"]["mixed32"] == refdata["methods"]["mixed32"],
            "Changed linked baseline",
        )
    ref, source, _ = baseline.quality.target(inputs, baseline.PROFILE, git)
    anchor, prior = control(inputs, git)
    retrieval_check.provenance(d, ref, sources(phase), git, builds=search_check.BUILDS)
    ev.check(
        d["config"] == config(phase)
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
        phase=phase,
    )
    stats = {m: {k: [] for k in CASES} for m in methods}
    for j, (entry, method) in enumerate(
        zip(d["trials"], config(phase)["order"], strict=True)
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
                    not (
                        phase in ("head", "qsa", "experts", "shared", "indexed", "rows")
                    )
                    or ev.fingerprint(row["paired"])
                    == ev.fingerprint(
                        d["methods"][method]["events"][k]
                        .get("route", {})
                        .get("paired", [])
                    )
                )
                and (
                    method != "bands"
                    or ev.fingerprint(row["groups"])
                    == ev.fingerprint(
                        d["methods"][method]["events"][k]["route"]["groups"]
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
    a.folder = a.folder or ROOT.parent / ("linked-" + a.phase)
    result = report(
        ev.read(a.folder / "pair.json"),
        a.inputs,
        a.git,
        phase=a.phase,
    )
    dst = a.folder / "summary.json"
    if a.write:
        dst.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    ev.check(ev.read(dst) == result, "Changed summary")
    print(result["tokens"], result["totals"])


if __name__ == "__main__":
    main()
