"""Audit BF16 checkpoint sizes, dispatch and full model outputs for edited prompts."""

import argparse
import json
from pathlib import Path

import attention_prefix_check as old
import evidence as ev
import expert_rows_check as prior
import retrieval_check
import search_check

OUT = ev.OUT.parent / "compact-delta"
SOURCES = old.SOURCES | {"compact_delta_run.py", "compact_delta_check.py"}
FAMILIES, BUDGET, CASES = old.FAMILIES, old.BUDGET, old.CASES
ORDER = "ABBA"
references = old.references
args = old.args


def cases(i):
    return old.cases(0 if i < 2 else 4)


def tensor_bytes(info, elements, arm, base):
    if info == {"bytes": elements * 2}:
        return info["bytes"]
    count = info["exceptions"]
    size = elements * 3 // 2 + count * 4
    ev.check(
        arm == "B"
        and info["base"] == base
        and type(count) is int
        and 0 <= count <= elements // 32
        and info["bytes"] == size,
        "Wrong bit packing, escape count or memory",
    )
    return size


def inventory(data, p, arm, limit):
    used = 0
    sizes = []
    for slot, z in zip(old.DELTA[: len(data)], data, strict=True):
        amount = (
            320 * p
            + 2**21
            + tensor_bytes(z["qkv"], 8192 * p, arm, 56)
            + tensor_bytes(z["output"], 4096 * p, arm, 53)
        )
        ev.check(z["layer"] == slot and amount == z["bytes"], "Wrong checkpoint arrays")
        sizes.append(amount)
        used += amount
    ev.check(
        used <= limit and (len(data) == 30 or used + 24896 * p + 2**21 > limit),
        "Budget or coverage changed",
    )
    return sizes


def counters(x, arm, n, profile, name, saved):
    m, p, qbytes, _, count = old.layout(n, profile)
    limit = BUDGET[profile]
    sizes = inventory(saved, p, arm, limit)
    anchor = name == "anchor"
    t = n - 7 if name == "shorter" else n
    ev.check(len(sizes) >= count, "Lost supported layers")
    if arm == "A":
        old.counters(x, "D", n, profile, name)
        return
    for slot, z in zip(old.QSA, x["qsa"], strict=True):
        matched = z["rows"]
        ev.check(
            z["layer"] == slot
            and z["tokens"] == t
            and z["storage"] == qbytes
            and type(matched) is int
            and 0 <= matched <= t
            and (matched == t or matched % 128 == 0)
            and (not anchor or matched == 0),
            "Invalid QSA reuse",
        )
    capacity = anchor and len(sizes) < 30 and sum(sizes) + 18752 * p + 2**21 <= limit
    for i, (slot, z) in enumerate(zip(old.DELTA, x["delta"], strict=True)):
        enabled = i < len(sizes)
        if enabled:
            allowed = ("save",) if anchor else ("hit", "changed")
        elif capacity and i == len(sizes):
            allowed = ("capacity",)
        else:
            allowed = ("budget",)
        ev.check(
            z["layer"] == slot
            and z["tokens"] == t
            and z["action"] in allowed
            and z["storage"] == (sizes[i] if enabled else 0)
            and z["rows"] == (p if z["action"] == "hit" else 0),
            "Unexpected reuse, capture or fallback",
        )
    ev.check(
        m >= t and x["scans"] == 30 + (len(sizes) + int(capacity) if anchor else 0),
        "Wrong scan count",
    )


def family(data, expected, key, profile):
    n = int(key.split("-")[0])
    ev.check(
        data["inputs"] == expected["inputs"]
        and ev.fingerprint(data["inputs"]) == prior.INPUTS[key],
        "Different inputs",
    )
    target = {x["case"]: x["proof"] for x in expected["passes"][0]["records"]}
    groups = {k: {"A": [], "B": []} for k in CASES}
    times = {"A": [], "B": []}
    bank = {}
    for i, (trial, arm) in enumerate(zip(data["passes"], ORDER, strict=True)):
        ev.check(trial["arm"] == arm, "Changed crossover")
        saved = trial["inventory"]
        ev.check(saved == bank.setdefault(arm, saved), "Non-reproducible storage")
        total = 0
        for name, row in zip(cases(i), trial["records"], strict=True):
            prior.timing(row, name, "B", n)
            counters(row, arm, n, profile, name, saved)
            ev.check(
                row["proof"] == target[name],
                "Different tokens, logits, scores or cache",
            )
            if name != "unrelated":
                total += row["total_ns"]
            groups[name][arm].append(row)
        times[arm].append(total / 1e6)
    for group in groups.values():
        a, b = group["A"][0], group["B"][0]
        ev.check(
            a["reuse"] == b["reuse"] and a["qsa"] == b["qsa"],
            "Changed expert or QSA reuse",
        )
        for left, right in zip(
            a["delta"][: len(bank["A"])], b["delta"][: len(bank["A"])], strict=True
        ):
            ev.check(
                left["action"] == right["action"] and left["rows"] == right["rows"],
                "Divergent checkpoint comparison",
            )
    stats = {
        k: {a: old.measure(v) for a, v in arms.items()} for k, arms in groups.items()
    }
    total = {k: sum(v) / 2 for k, v in times.items()}
    delta = {a: sum(item["bytes"] for item in bank[a]) for a in "AB"}
    roots = 10 * old.layout(n, profile)[2] + prior.memory(n)
    return {
        "cases": stats,
        "wall_ms": total,
        "storage": {a: roots + delta[a] for a in "AB"},
        "delta": delta,
        "layers": {a: len(bank[a]) for a in "AB"},
        "common_bytes": {
            a: sum(row["bytes"] for row in bank[a][: len(bank["A"])]) for a in "AB"
        },
        "peak": {a: max(f[a]["peak"] for f in stats.values()) for a in "AB"},
        "ratios": {"A/B": total["A"] / total["B"]},
        "paired": [a / b for a, b in zip(times["A"], times["B"], strict=True)],
        "with_unrelated_ms": {
            a: total[a] + stats["unrelated"][a]["wall_ms"] for a in "AB"
        },
    }


def audit(d, refs, ctrl, profile, git, *, initial=False):
    retrieval_check.provenance(d, refs[0], SOURCES, git, builds=search_check.BUILDS)
    if initial:
        ev.check(
            profile == "channel4"
            and d["verified"]
            == "97f390325f747d67bd5fd193e9fbe027acb407e31228e4718874c5cf296c2dbd"
            and "mapped_grams" not in d,
            "Expected the first completed Channel4 control",
        )
    else:
        ev.check(
            d["mapped_grams"] is (profile == "lossless-plus"),
            "Incorrect n-gram backing",
        )
    ev.check(
        d["profile"] == profile
        and d["settings"] == prior.settings(profile)
        and d["budget"] == BUDGET[profile]
        and d["steps"] == prior.STEPS
        and d["corpus"] == prior.CORPUS
        and d["model_cache"] == refs[3]
        and d["experts"] == ev.fingerprint(ctrl)
        and list(d["families"]) == list(FAMILIES)
        and len({b["kernel"]["commit"] for b in d["build"].values()}) == 1,
        "Wrong model, inputs or settings",
    )
    return {
        k: family(v, ctrl["families"][k], k, profile) for k, v in d["families"].items()
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    args(p)
    p.add_argument("folder", type=Path, nargs="?", default=OUT)
    p.add_argument("--write", action="store_true")
    p.add_argument("--git", action="store_true")
    a = p.parse_args()
    rows = {}
    builds = None
    for profile in prior.PROFILES:
        d = ev.read(a.folder / (profile + ".json"))
        rows[profile] = audit(d, *references(a, profile), profile, a.git)
        if builds is None:
            builds = d["build"]
        ev.check(d["build"] == builds, "Different packages")
        for k, row in rows[profile].items():
            print(profile, k, row["ratios"], row["paired"])
    first = a.folder / "channel4-initial.json"
    if first.exists():
        rows["channel4-initial"] = audit(
            ev.read(first), *references(a, "channel4"), "channel4", a.git, initial=True
        )
        for name, row in rows["channel4-initial"].items():
            for field in ("common_bytes", "storage", "layers", "delta"):
                ev.check(
                    row[field] == rows["channel4"][name][field],
                    "Different storage in repeat run",
                )
    dst = a.folder / "summary.json"
    raw = json.dumps(rows, allow_nan=False, indent=2, sort_keys=True) + "\n"
    if a.write:
        dst.write_text(raw)
    ev.check(dst.read_text() == raw, "Stale compact-delta summary")


if __name__ == "__main__":
    main()
