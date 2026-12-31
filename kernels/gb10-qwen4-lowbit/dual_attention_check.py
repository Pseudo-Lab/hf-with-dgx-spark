"""Compare jointly captured GB10 INT8 graphs using the same verifier and draft."""

import argparse
import json
from pathlib import Path
from statistics import median

import byte_attention_check as previous
import evidence as ev
import retrieval_check
import search_check
import short_mixer_check as common
import signed_check

OUT = ev.OUT.parent / "dual-attention"
PROFILES = ("channel4", "ring-mid")
ARMS = ("signed", "dual")
ORDER = ("ABBA" + "BAAB") * 2
COLD = ORDER * 2
SEED = 79146
SOURCES = previous.SOURCES | {"dual_attention_run.py", "dual_attention_check.py"}
# Number of input channels, output channels, layers, matrices per layer.
SHAPES = {
    "qkv": (2048, 12288, 30, 2),
    "query": (2048, 8192, 10, 1),
    "out": (4096, 2048, 40, 1),
}
PAIRS = {"qkv": range(2, 9), "query": range(2, 9), "out": (3, 5, 6)}
# Ten extra signed query matrices. The paired scales are additional for all 110.
Q = 10 * 8192 * 2048
EXTRA = Q * 130 // 128 + (Q + signed_check.BYTES * 128 // 130) * 2 // 128


def arm(name):
    return {"A": "signed", "B": "dual"}[name]


def expected():
    names = []
    for n in range(1, 9):
        d = 1 if n == 1 else n + n % 2
        for i in range(40):
            if i % 4 != 3:
                names.append(f"z_dual_2048_{n}" if n > 1 else "z_sq_2048_1")
            elif n > 1:
                names.append(f"dual_2048_{n}")
            if n in PAIRS["out"]:
                names.append(f"dual_4096_{n}")
            elif n >= 3:
                names.append(f"sq_4096_{d}")
    return names


def names(calls):
    ev.check(
        calls.keys() == set(ARMS) and calls["dual"] == expected(),
        "Unexpected paired projection schedule",
    )
    signed_check.expect(calls["signed"])


def gate(row, kind, n):
    _, m, layers, parts = SHAPES[kind]
    ev.check(
        row["op"] == kind
        and row["width"] == n
        and row["layers"] == layers
        and row["outputs"] == m * layers * n
        and len(row["hashes"]) == layers * parts,
        "Changed shape or layer count",
    )
    for digest in row["hashes"]:
        ev.sha(digest)
    groups = {a: [] for a in ARMS}
    for key, (mode, value) in zip(COLD, row["us"], strict=True):
        ev.check(
            mode == arm(key) and ev.finite(value) and value > 0, "Invalid cold timing"
        )
        groups[mode].append(value / layers)
    values = {a: median(group) for a, group in groups.items()}
    return {
        "us": values,
        "elements": row["outputs"],
        "paired": n in PAIRS[kind],
        "faster": sum(x > y for x, y in zip(*groups.values(), strict=True)),
        "gain_pct": 100 * (values["signed"] / values["dual"] - 1),
    }


def speed(rows):
    ev.check(len(rows) == len(ORDER), "Expected forward and reverse runs")
    values = {
        a: [
            x
            for key, sample in zip(ORDER, rows, strict=True)
            if arm(key) == a
            for x in sample
        ]
        for a in ARMS
    }
    base, trial = [common.rates(v) for v in values.values()]
    diffs = [
        common.compare(common.rates([u]), common.rates([v]))
        for u, v in zip(*values.values(), strict=True)
    ]
    result = {
        "rates": dict(zip(ARMS, (base, trial), strict=True)),
        "gain_pct": common.compare(base, trial),
    }
    for key in ("all_tok_s", "decode_tok_s"):
        diff = [x[key] for x in diffs]
        result[key] = {
            "faster": sum(x > 0 for x in diff),
            "pairs": len(diff),
            "median_pct": median(diff),
        }
    return result


def model(d, profile, ctrl, prior):
    names(d["calls"])
    ev.check(
        d["settings"]
        == dict(common.source.settings(profile, "rust"), rust_dual_attn=True)
        and d["draft"] == common.source.layout(common.source.LARGE)
        and d["signed_bytes"] == signed_check.BYTES + EXTRA
        and d["prefill_bytes"] == common.source.greedy_check.RESIDENT
        and d["peak"] >= d["prefill_bytes"] + d["signed_bytes"]
        and d["proof"] == prior["proof"]
        and d["proof"].keys() == common.CASES.keys(),
        "Changed model, tables or traces",
    )
    cache = sum(common.proof(d["proof"][k], n) for k, n in common.CASES.items())
    for k in ("short", "code"):
        ev.check(
            d["proof"][k] == common.mask(ctrl["traces"][k]), "Different classic trace"
        )
    ev.sha(d["schedule"])
    stamp = {"proof": ev.fingerprint(d["proof"]), "schedule": d["schedule"]}
    ev.check(
        d["checked"] == {key: stamp for key in ARMS}, "Unmatched proof or MTP history"
    )
    samples = []
    for mode, trial in zip(ORDER, d["trials"], strict=True):
        ev.check(
            trial["mode"] == arm(mode) and trial["schedule"] == stamp["schedule"],
            "Changed timing order or proposals",
        )
        for k, x in zip(common.CASES, trial["timed"], strict=True):
            ev.check(x["case"] == k, "Changed inputs")
            common.clock(x, d["proof"][k])
        samples.append(trial["timed"])
    return {
        "total": speed(samples),
        "prompts": {
            name: speed([[x[i]] for x in samples])
            for i, name in enumerate(common.CASES)
        },
        "peak": d["peak"],
        "cache": cache,
        "positions": 128 * len(common.CASES),
        "logits": 128 * len(common.CASES) * ev.V,
        "extra_bytes": EXTRA,
    }


def audit(d, profile, refs, git, prior):
    ref, ctrl, _, sha = refs
    retrieval_check.provenance(d, ref, SOURCES, git, builds=search_check.BUILDS)
    ev.check(
        d["profile"] == profile
        and d["control"] == ev.fingerprint(ctrl)
        and d["seed_cold"] == SEED
        and d["cache"] == sha
        and len({x["kernel"]["commit"] for x in d["build"].values()}) == 1
        and prior["profile"] == profile
        and prior["cache"] == sha
        and prior["control"] == d["control"],
        "Unexpected run context",
    )
    cold = {
        f"{kind}-{n}": gate(record, kind, n)
        for (kind, n), record in zip(
            ((op, n) for op in SHAPES for n in range(1, 9)), d["cold"], strict=True
        )
    }
    totals = {
        arm: sum(
            row["us"][arm] * SHAPES[key.split("-")[0]][2] for key, row in cold.items()
        )
        for arm in ARMS
    }
    return {
        "cold": cold,
        "all_us": totals,
        "elements": sum(x["elements"] for x in cold.values()),
        "model": model(d, profile, ctrl, prior),
    }


def prior_data(profile):
    return ev.read(previous.OUT / (profile + ".json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    common.source.q.args(p)
    p.add_argument("folder", type=Path, nargs="?", default=OUT)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    totals = {}
    for profile in PROFILES:
        d = ev.read(a.folder / (profile + ".json"))
        stats = audit(
            d, profile, common.source.references(a, profile), a.git, prior_data(profile)
        )
        totals[profile] = stats
        print(profile, stats["all_us"], stats["model"]["total"])
    raw = json.dumps(totals, indent=2, allow_nan=False, sort_keys=True) + "\n"
    output = a.folder / "summary.json"
    if a.write:
        output.write_text(raw)
    ev.check(output.read_text() == raw, "Outdated paired projection results")
