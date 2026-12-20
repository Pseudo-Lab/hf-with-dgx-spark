"""Check GB10 narrow BF16 projections against both native and MTP paths."""

import argparse
import json
from pathlib import Path

import evidence as ev
import linked_dense_check as linked
import retrieval_check
import search_check

dense = linked.dense
speed = linked.speed
ROOT = linked.ROOT.parent / "narrow-dense"
SOURCES = linked.SOURCES | {"narrow_dense_run.py", "narrow_dense_check.py"}
CASES = ("conv", "prose")
CONTROL = linked.CONTROL
MODES = ("original", "narrow")
ORDER = MODES + MODES[::-1]
WIDTHS = tuple(range(2, 9))
LAYERS = {"joint": 30, "query": 10, "out": 40}
PLAN = {
    "joint_6": ["narrow_bf_24", 4],
    "joint_8": ["narrow_bf_54", 8],
    "query_6": ["narrow_bf_24", 4],
    "query_8": ["narrow_bf_54", 8],
    "out_2": ["narrow_bf_68", 2],
    "out_4": ["narrow_bf_74", 4],
    "out_6": ["narrow_bf_84", 8],
    "out_8": ["narrow_bf_98", 8],
}


def policy():
    return dense.policy() | {
        "prompts": list(CASES),
        "widths": list(WIDTHS),
        "order": list(ORDER),
        "narrow": PLAN,
        "control": CONTROL,
    }


def timing_order():
    return [
        (mode, k)
        for i, mode in enumerate(ORDER)
        for k in (CASES if i < 2 else CASES[::-1])
    ]


def selected(name, n, proj):
    ev.check(name in MODES and n in WIDTHS and proj in LAYERS, "Unknown block")
    width = n + (n % 2)
    key = f"{proj}_{width}"
    if name == "narrow" and key in PLAN:
        return PLAN[key][0]
    prefix = "out" if proj == "out" else "in"
    return f"attn_{prefix}_d{width}"


def calls(mode, n):
    return {
        proj + ":" + selected(mode, n, proj): count for proj, count in LAYERS.items()
    }


def score(d, anchor):
    expected = {k: anchor["checked"][CONTROL][k] for k in CASES}
    ev.check(set(d["checks"]) == set(MODES), "Missing proof")
    used = {}
    for k in CASES:
        hist = expected[k]["widths"]
        ev.check(set(hist) == set(map(str, WIDTHS)), "Different verifier lengths")
        freq = {w: hist[str(w)][0] for w in WIDTHS}
        changed = {
            k: sum(
                freq[n] * v
                for n in WIDTHS
                if selected("original", n, k) != selected("narrow", n, k)
            )
            for k, v in LAYERS.items()
        }
        ev.check(sum(changed.values()) > 0, "No projection selected")
        used[k] = {"widths": list(freq.values()), "changed": changed}
    for mode in MODES:
        item = d["checks"][mode]
        ev.check(
            item["capture"] == {str(n): calls(mode, n) for n in WIDTHS}
            and item["events"] == expected,
            "Changed capture, scores or verifier",
        )
    samples = {mode: {k: [] for k in CASES} for mode in MODES}
    for (mode, k), row in zip(timing_order(), d["runs"], strict=True):
        proof = d["proof"][k]
        ev.check(
            row["mode"] == mode
            and row["case"] == k
            and row["output"] == proof["output"]
            and row["cache"] == ev.fingerprint(proof["cache"])
            and all(
                row[key] == expected[k][key]
                for key in ("history", "periodic", "widths")
            ),
            "Timed generation changed",
        )
        samples[mode][k].append(speed.rates(row, proof["tokens"], k))
    rates = {}
    for mode, record in samples.items():
        rates[mode] = {}
        for k, values in record.items():
            t = sum(i["ms"] for i in values)
            rates[mode][k] = 1000 * len(values) * d["proof"][k]["tokens"] / t
        total = sum(d["proof"][k]["tokens"] for k in CASES)
        rates[mode]["all"] = (
            total * 2000 / sum(v["ms"] for a in record.values() for v in a)
        )
    return {
        "samples": samples,
        "work": used,
        "tps": rates,
        "speedup": {
            k: rates["narrow"][k] / rates["original"][k] for k in rates["original"]
        },
    }


def report(d, prior, records, git):
    ref, anchor = linked.previous(prior, records, git)
    retrieval_check.provenance(d, ref, SOURCES, git, builds=search_check.BUILDS)
    gold = {k: ref["proof"][k] for k in CASES}
    ev.check(
        d["config"] == policy()
        and d["target"] == ref["target"]
        and d["fixtures"] == ref["fixtures"]
        and d["reference"] == ref["verified"]
        and d["prior"] == anchor["verified"]
        and d["storage"] == anchor["storage"]
        and d["proof"] == gold
        and type(d["peak"]) is int
        and 0 < d["peak"] < 100 * 2**30
        and len({b["kernel"]["commit"] for b in d["build"].values()}) == 1,
        "Changed BF16 inputs, native reference or packages",
    )
    n = sum(v["tokens"] for v in gold.values())
    return score(d, anchor) | {
        "counts": {
            "tokens": n,
            "logits": n * ev.V,
            "cache": sum(speed.work(k, v) for k, v in gold.items()),
        }
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=ROOT)
    p.add_argument("--prior", type=Path, default=dense.ROOT)
    p.add_argument("--records", type=Path, default=ev.OUT)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    result = report(ev.read(a.folder / "measure.json"), a.prior, a.records, a.git)
    path = a.folder / "summary.json"
    if a.write:
        path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    ev.check(ev.read(path) == result, "Wrong attention summary")
    print(result["counts"], result["speedup"])


if __name__ == "__main__":
    main()
