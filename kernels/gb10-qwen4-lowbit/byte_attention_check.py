"""Check all cold projections and both orders of three exact INT8 layouts."""

import argparse
import json
from pathlib import Path
from statistics import median

import evidence as ev
import retrieval_check
import search_check
import short_mixer_check as common
import signed_check

OUT = ev.OUT.parent / "byte-attention"
PROFILES = ("ring-mid", "channel4")
ARMS = ("lane", "signed", "byte")
SEED = 7583
COLD = tuple(a for step in range(3) for a in (*ARMS[step:], *ARMS[:step]))
COLD = (COLD + COLD[::-1]) * 2
ORDER = ARMS + ARMS[::-1]
SOURCES = (
    common.SOURCES
    | signed_check.SOURCES
    | {"byte_attention_run.py", "byte_attention_check.py"}
)


def settings(profile, arm):
    ev.check(profile in PROFILES and arm in ARMS, "Unknown INT8 comparison")
    return dict(
        common.source.settings(profile, "rust"),
        rust_int8=arm == "signed",
        rust_byte_attn=arm == "byte",
    )


def gate(row, k, n):
    m, layers, outputs = (12288, 30, 60) if k == 2048 else (2048, 40, 40)
    ev.check(
        row["k"] == k
        and row["width"] == n
        and row["layers"] == layers
        and row["outputs"] == m * n * layers
        and len(row["hashes"]) == outputs,
        "Changed cold projection or width",
    )
    for key in row["hashes"]:
        ev.sha(key)
    groups = {a: [] for a in ARMS}
    for (arm, us), expected in zip(row["us"], COLD, strict=True):
        ev.check(
            arm == expected and ev.finite(us) and us > 0, "Bad cold timing or order"
        )
        groups[arm].append(us / layers)
    times = {a: median(c) for a, c in groups.items()}
    return {
        "us": times,
        "elements": row["outputs"],
        "gain_pct": {a: 100 * (times[a] / times["byte"] - 1) for a in ARMS[:-1]},
        "faster_than": {
            a: sum(b < x for x, b in zip(groups[a], groups["byte"], strict=True))
            for a in ARMS[:-1]
        },
    }


def names(arm, calls):
    ev.check(arm in ARMS, "Unknown path")
    if arm == "signed":
        signed_check.expect(calls)
        return
    expected = []
    if arm == "byte":
        for n in range(1, 9):
            for i in range(40):
                if i % 4 != 3:
                    expected.append(f"byte_2048_{n}")
                expected.append(f"byte_4096_{n}")
    ev.check(calls == expected, "Unexpected byte projection capture")


def model(d, profile, ctrl):
    baseline = d["proof"]
    ev.check(baseline.keys() == common.CASES.keys(), "Missing proof")
    cache = 0
    for case, n in common.CASES.items():
        cache += common.proof(baseline[case], n)
        if case in ("short", "code"):
            ev.check(
                baseline[case] == common.mask(ctrl["traces"][case]),
                "Different classic trace",
            )
    ev.sha(d["schedule"])
    samples = {a: [] for a in ARMS}
    peaks = {a: [] for a in ARMS}
    resident = {a: [] for a in ARMS}
    for arm, row in zip(ORDER, d["passes"], strict=True):
        names(arm, row["calls"])
        ev.check(
            row["arm"] == arm
            and row["settings"] == settings(profile, arm)
            and row["proof"] == ev.fingerprint(baseline)
            and row["schedule"] == d["schedule"]
            and type(row["peak"]) is int
            and type(row["live"]) is int
            and row["peak"] >= row["live"] >= common.source.greedy_check.RESIDENT
            and row["signed_bytes"] == (signed_check.BYTES if arm == "signed" else 0)
            and row["prefill_bytes"] == common.source.greedy_check.RESIDENT
            and row["delta_bytes"] == 7864320
            and (row["gate_kv_bytes"] > 0) == (profile == "ring-mid"),
            "Different target, buffers, score hashes or draft trace",
        )
        for r, name in zip(
            row["timed"], [*common.CASES, *reversed(common.CASES)], strict=True
        ):
            ev.check(r["case"] == name, "Changed input order")
            common.clock(r, baseline[name])
        peaks[arm].append(row["peak"])
        resident[arm].append(row["live"])
        samples[arm].append(row["timed"])
    pooled = {a: common.rates(x + y) for a, (x, y) in samples.items()}
    by_order = {a: [common.rates(x), common.rates(y)] for a, (x, y) in samples.items()}
    return {
        "rates": pooled,
        "orders": by_order,
        "peak": peaks,
        "live": resident,
        "logits": 128 * len(baseline) * ev.V,
        "cache": cache,
        "gain_pct": {a: common.compare(pooled[a], pooled["byte"]) for a in ARMS[:-1]},
        "ordered_gains": {
            a: [
                common.compare(x, y)
                for x, y in zip(by_order[a], by_order["byte"], strict=True)
            ]
            for a in ARMS[:-1]
        },
        "by_prompt": {
            name: {
                a: common.rates([r for rows in runs for r in rows if r["case"] == name])
                for a, runs in samples.items()
            }
            for name in baseline
        },
    }


def audit(d, profile, refs, git):
    ref, ctrl, _, sha = refs
    retrieval_check.provenance(d, ref, SOURCES, git, builds=search_check.BUILDS)
    ev.check(
        d["profile"] == profile
        and d["control"] == ev.fingerprint(ctrl)
        and d["seed_cold"] == SEED
        and d["cache"] == sha
        and len({q["kernel"]["commit"] for q in d["build"].values()}) == 1,
        "Source, model or input seed mismatch",
    )
    cold = {
        f"{k}-{n}": gate(row, k, n)
        for (k, n), row in zip(
            ((k, n) for k in (2048, 4096) for n in range(1, 9)), d["cold"], strict=True
        )
    }
    totals = {
        a: sum(
            t["us"][a] * (30 if name.startswith("2048") else 40)
            for name, t in cold.items()
        )
        for a in ARMS
    }
    return {
        "cold": cold,
        "elements": sum(t["elements"] for t in cold.values()),
        "projection_us": totals,
        "model": model(d, profile, ctrl),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    common.source.q.args(p)
    p.add_argument("folder", type=Path, nargs="?", default=OUT)
    p.add_argument("--write", action="store_true")
    p.add_argument("--git", action="store_true")
    a = p.parse_args()
    summary = {}
    for profile in PROFILES:
        d = ev.read(a.folder / (profile + ".json"))
        summary[profile] = audit(
            d, profile, common.source.references(a, profile), a.git
        )
        print(profile, summary[profile]["elements"], summary[profile]["model"]["rates"])
    raw = json.dumps(summary, indent=2, allow_nan=False) + "\n"
    path = a.folder / "summary.json"
    if a.write:
        path.write_text(raw)
    ev.check(path.read_text() == raw, "Stale byte projection summary")


if __name__ == "__main__":
    main()
