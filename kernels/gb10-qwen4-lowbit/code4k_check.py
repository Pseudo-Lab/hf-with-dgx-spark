"""Audit single-stream code requests and separate target identity from proposal choice."""

import argparse
import ast
import json
import re
from pathlib import Path
from statistics import median

import block_check
import code4k as inputs
import context_check as prior
import evidence as ev
import retrieval_check
import search_check

NATIVE, LOSSLESS, CHANNEL = prior.PROFILES
RING = "ring-mid"
PROFILES = (*prior.PROFILES, RING)
SOURCES = prior.SOURCES | {
    "code4k.py",
    "code4k_run.py",
    "code4k_check.py",
    "block_check.py",
}
CAPACITY = 8192
DFLASH = {"draft-bf16": (None, False), "draft-rust": (4, True)}
SERIES = "series"
DIRECT = "direct"


def shape(text):
    """A syntax indicator only. Do not import, evaluate or execute generated code."""
    parts = re.findall(r"```(?:python|py)?[ \t]*\r?\n(.*?)\r?\n```", text, re.DOTALL)
    source = parts[0] if parts else text
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError):
        return "unparsed"
    return (
        "task_func"
        if any(
            isinstance(node, ast.FunctionDef) and node.name == "task_func"
            for node in tree.body
        )
        else "parsed"
    )


def plan(profile):
    ev.check(profile in PROFILES, "Unknown target")
    return [DIRECT] if profile == NATIVE else [DIRECT, SERIES, *DFLASH]


def controls(a, profile):
    if profile == RING:
        ref, ctrl, _, sha = prior.common.references(a, profile)
        return ref, ctrl, sha
    return prior.identities(a, profile)


def policy(profile, method):
    ev.check(method in plan(profile), "Unexpected draft")
    if method == DIRECT:
        return None
    if method == SERIES:
        cfg = prior.policy(CHANNEL if profile == CHANNEL else LOSSLESS)
        return {
            "configuration": cfg,
            "layout": prior.common.layout(cfg["ko_prefix"]),
            "layers": 4,
        }
    b, idx = DFLASH[method]
    src = block_check.greedy
    return {
        "bits": b,
        "binary": idx,
        "sha": src.DF_SHA,
        "revision": src.DF_ID,
        "bytes": block_check.size(b, idx),
        "layers": 20 if b else 0,
        "window": 2048,
    }


def proof_size(proof, meta):
    tokens = 0
    elements = 0
    for item, prompt in zip(proof, meta["rows"], strict=True):
        n = item["tokens"]
        ev.check(
            type(n) is int
            and 2 <= n <= inputs.LIMIT
            and type(item["eos"]) is bool
            and (item["eos"] or n == inputs.LIMIT)
            and item["shape"] in ("unparsed", "parsed", "task_func")
            and prompt["length"] + n - 1 <= CAPACITY,
            "Incomplete generation",
        )
        ev.sha(item["output"])
        ev.sha(item["logits"])
        elements += ev.cache_size(item["cache"], prompt["length"] + n - 1)
        tokens += n
    return {"tokens": tokens, "logits": tokens * ev.V, "cache": elements}


def order(native):
    lanes = list(range(inputs.LANES))
    return [lanes] if native else [lanes, lanes[::-1]]


def counts(method, events, n):
    if method in DFLASH:
        ev.check(
            all(k == d and k in (1, 2, 3, 5, 7) and c == 0 for d, k, _, c in events),
            "Unexpected parallel depth",
        )
    mode = "reference" if method == DIRECT else SERIES if method == SERIES else "mtp"
    values = prior.dash.events(events, n, inputs.LIMIT, mode)
    return {k: values[k] for k in ("blocks", "matched", "copied")}


def rates(runs, proof, method, native):
    data = [[] for _ in range(inputs.LANES)]
    for run, indices in zip(runs, order(native), strict=True):
        for item, i in zip(run, indices, strict=True):
            ref = proof[i]
            first, last, end = [item[k + "_ns"] for k in ("first", "last", "total")]
            ev.check(
                type(item["lane"]) is int
                and item["lane"] == i
                and type(item["tokens"]) is int
                and item["tokens"] == ref["tokens"]
                and item["output"] == ref["output"]
                and item["cache"] == (None if native else ev.fingerprint(ref["cache"]))
                and all(type(v) is int for v in [first, last, end])
                and 0 < first < last <= end,
                "Changed answer, cache or timing",
            )
            counts(method, item["events"], ref["tokens"])
            if data[i]:
                ev.check(
                    data[i][0]["events"] == item["events"],
                    "Changed verification schedule",
                )
            data[i].append(item)
    rows = []
    for i, items in enumerate(data):
        n = proof[i]["tokens"]
        ttft = median(v["first_ns"] for v in items)
        decode = median(v["last_ns"] - v["first_ns"] for v in items)
        wall = median(v["total_ns"] for v in items)
        rows.append(
            {
                "task": i,
                "tokens": n,
                "eos": proof[i]["eos"],
                "syntax": proof[i]["shape"],
                "first_s": ttft / 1e9,
                "decode_tps": (n - 1) * 1e9 / decode,
                "wall_tps": n * 1e9 / wall,
                "decode_ns": decode,
                "wall_ns": wall,
                **counts(method, items[0]["events"], n),
            }
        )
    total = sum(v["tokens"] for v in rows)
    return {
        "rows": rows,
        "decode_tps": (total - inputs.LANES) * 1e9 / sum(v["decode_ns"] for v in rows),
        "wall_tps": total * 1e9 / sum(v["wall_ns"] for v in rows),
        "first_s": median(v["first_s"] for v in rows),
        "wall_s": sum(v["wall_ns"] for v in rows) / 1e9,
        "blocks": sum(v["blocks"] for v in rows),
        "matched": sum(v["matched"] for v in rows),
    }


def audit(d, a, profile, native):
    base, ctrl, sha = controls(a, profile)
    retrieval_check.provenance(d, base, SOURCES, a.git, builds=search_check.BUILDS)
    meta = d["inputs"]
    inputs.validate(meta)
    same = profile == NATIVE
    ev.check(
        d["profile"] == profile
        and d["cache"] == sha
        and d["capacity"] == CAPACITY
        and d["target"] == ev.fingerprint(ctrl["traces"])
        and d["baseline"] == (None if same else native["verified"])
        and 0 < d["peak"] < 100 * (1 << 30)
        and list(d["arms"]) == plan(profile),
        "Changed study controls",
    )
    anchor = d["arms"][DIRECT]["proof"]
    volume = proof_size(anchor, meta)
    standard = anchor if same else native["arms"][DIRECT]["proof"]
    if profile == LOSSLESS:
        ev.check(anchor == standard, "Changed lossless BF16 output")
    result = {
        "volume": volume,
        "matching_answers": sum(
            x["output"] == y["output"] for x, y in zip(anchor, standard, strict=True)
        ),
        "arms": {},
    }
    for method, row in d["arms"].items():
        cfg = None if method == DIRECT else prior.common.settings(profile, "rust")
        ev.check(
            row["settings"] == cfg
            and row["draft"] == policy(profile, method)
            and row["prefill_bytes"]
            == (0 if same else prior.common.greedy_check.RESIDENT)
            and row["proof"] == anchor,
            "Changed policy, logits, IDs or final cache",
        )
        m = rates(row["runs"], anchor, method, same)
        baseline = result["arms"].get(DIRECT, m)
        m["wall_speedup"] = baseline["wall_s"] / m["wall_s"]
        result["arms"][method] = m
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=inputs.OUT)
    prior.common.q.args(p)
    p.add_argument("--write", action="store_true")
    p.add_argument("--git", action="store_true")
    a = p.parse_args()
    result = {}
    native = None
    meta = ev.read(a.folder / "inputs.json")
    inputs.validate(meta)
    for profile in PROFILES:
        d = ev.read(a.folder / (profile + ".json"))
        ev.check(d["inputs"] == meta, "Unpaired input")
        result[profile] = audit(d, a, profile, native)
        if profile == NATIVE:
            native = d
        for k, v in result[profile]["arms"].items():
            print(profile, k, round(v["decode_tps"], 2), round(v["wall_tps"], 2))
    out = a.folder / "summary.json"
    if a.write:
        out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    ev.check(ev.read(out) == result, "Stale coding comparison")


if __name__ == "__main__":
    main()
