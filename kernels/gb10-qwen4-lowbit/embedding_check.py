"""Verify all compressed embedding bytes and the same P4 model before and after."""

import argparse
import json
from pathlib import Path
from statistics import median

import blend_plan
import budgets
import compact_mtp_check as common
import compact_timing
import evidence as ev
import holdout
import retrieval_check
import search_check

OUT = ev.OUT.parent / "compact-embeddings"
PROFILE = "microscale"
ORDER = "ABBA"
CPU = "2d4d7b7ec7d8985a55b065be38ba533e31cd0966fcf7240c5a6dbadaf8f0c330"
N, S = ev.V * 2048, budgets.ROWS
TILES = (1, 8, 128, 2048)
REPEATS = 11
SOURCES = common.SOURCES | {
    "embedding_oracle.py",
    "embedding_run.py",
    "embedding_check.py",
    "compact_timing.py",
    "answer_time.py",
    "paired.py",
    "blend_plan.py",
    "budgets.py",
}


def layout(oracle):
    ev.check(ev.fingerprint(oracle) == CPU, "Changed CPU encoder result")
    tokens, grams = oracle["tokens"], oracle["grams"]
    ev.check(
        tokens["bytes"]
        == {
            "weight": N,
            "offsets": 4 * (N // 128 + 1),
            "tags": N // 4,
            "tail": 4 * ((tokens["tail"] + 3) // 4 + 1),
        }
        and grams["bytes"]
        == {
            "codes": 11 * S // 8,
            "offsets": 4 * (S // 512 + 1),
            "literals": grams["raw"] * 2,
        }
        and 0 <= tokens["literals"] <= tokens["secondary"] <= N
        and 0
        <= tokens["tail"] * 8 - 3 * tokens["secondary"] - 8 * tokens["literals"]
        <= 7 * (N // 128)
        and 0 <= grams["misses"] <= grams["raw"] <= S
        and grams["raw"] - grams["misses"] <= 479 * grams["overflow"],
        "Invalid literal counts or padding",
    )
    old = blend_plan.footprint([3] * 40)
    before = old["resident_bytes"]
    saved = 2 * (N + S) - sum(tokens["bytes"].values()) - sum(grams["bytes"].values())
    after = before - saved
    ev.check(after <= blend_plan.LIMIT < before, "Four-bit budget")
    return {
        "parameters": budgets.PARAMETERS,
        "before": before,
        "after": after,
        "saved": saved,
        "before_bpw": 8 * before / budgets.PARAMETERS,
        "after_bpw": 8 * after / budgets.PARAMETERS,
        "spare": blend_plan.LIMIT - after,
        "tables": old["constant_bytes"],
    }


def schedule():
    return [(k, i) for i in range(REPEATS) for k in (ORDER if i % 2 == 0 else "BAAB")]


def latencies(rows):
    ev.check(
        [(x, i) for x, i, _ in rows] == schedule()
        and all(ev.finite(t) and t > 0 for _, _, t in rows),
        "Incomplete embedding timings",
    )
    a, b = [median(t for x, _, t in rows if x == k) for k in "AB"]
    return {"original_us": a, "compact_us": b, "speedup": a / b}


def storage(data, oracle, compact):
    sizes = layout(oracle)
    target = sizes["after" if compact else "before"]
    ev.check(
        data["payload"] == target - sizes["tables"]
        and data["tables"] == sizes["tables"]
        and data["compact"] is compact,
        "Changed weight budget or condition",
    )
    if compact:
        ev.check(
            type(data["pack_and_check_ns"]) is int
            and data["pack_and_check_ns"] > 0
            and data["packed"]
            == {k: {f: v[f] for f in ("bytes", "sha256")} for k, v in oracle.items()},
            "Host and GPU streams disagree",
        )
    else:
        ev.check(
            data["pack_and_check_ns"] == 0 and data["packed"] is None,
            "Control must keep both original tables",
        )


def verify(d, refs, oracle, git):
    ref, ctrl, answers, sha = refs
    retrieval_check.provenance(d, ref, SOURCES, git, builds=search_check.BUILDS)
    ev.check(
        len({v["kernel"]["commit"] for v in d["build"].values()}) == 1
        and d["profile"] == PROFILE
        and d["oracle"] == CPU
        and d["cache"] == sha
        and d["control"] == ctrl["verified"]
        and d["answers"] == answers["verified"],
        "Wrong profile, build or control",
    )
    return ctrl, answers["results"]


def audit_tables(d, refs, oracle, git):
    ctrl, _ = verify(d, refs, oracle, git)
    storage(d["storage"], oracle, True)
    ev.check(
        d["before"] + blend_plan.TABLES == layout(oracle)["before"]
        and d["checked"] == {"tokens": N, "scales": S, "w3": S * 128}
        and d["traces"] == ev.fingerprint(ctrl["traces"])
        and d["wiki"] == ctrl["wiki"],
        "Different table, classic traces or WikiText scores",
    )
    ev.check(
        set(d["timings"]) == {"tokens", "grams"}
        and all(set(t) == {str(n) for n in TILES} for t in d["timings"].values()),
        "Missing row measurements",
    )
    return {
        "sizes": layout(oracle),
        "wiki": ev.distribution(d["wiki"], exact=False),
        "timings": {
            name: {n: latencies(rows) for n, rows in values.items()}
            for name, values in d["timings"].items()
        },
    }


def verify_run(item, key, ctrl, oracle):
    storage(item["storage"], oracle, key == "B")
    common.account(item, PROFILE, "subset", ctrl, prefix=common.LARGE)
    ev.check(
        item["preflight"]
        == {
            "condition": key,
            "wide_suffix": False,
            "rust_shortlist": True,
            "thresholds": None,
        },
        "Changed draft settings",
    )


def audit_answers(d, refs, oracle, test, git):
    ctrl, labels = verify(d, refs, oracle, git)
    ev.check(
        d["tables"] == test["verified"]
        and d["inputs"] == holdout.INPUT_SHA
        and d["depth"] == 7
        and d["bits"] == common.expert_check.PACK
        and d["capacity"] == 2048
        and d["full"].keys() == set(ORDER)
        and d["full"]["A"] == d["full"]["B"]
        and len(d["runs"]) == len(ORDER),
        "Unexpected workload or different output proofs",
    )
    result = {}
    for m, k in zip(d["runs"], ORDER, strict=True):
        verify_run(m, k, ctrl, oracle)
    for key in "AB":
        pair = [m for m in d["runs"] if m["preflight"]["condition"] == key]
        details = [
            common.rust.detail(
                {"full": d["full"][key], "timed": m["timed"]},
                labels,
                wide=True,
                screened=False,
            )
            for m in pair
        ]
        result[key] = {
            "pooled": common.rust.rates(
                pair[0]["timed"] + pair[1]["timed"], labels * 2
            ),
            "timing": [row["rates"]["all"] for row in details],
            "peak": max(m["peak"] for m in pair),
            "conversion_ns": [m["storage"]["pack_and_check_ns"] for m in pair],
            "positions": details[0]["positions"],
            "logits": details[0]["logits"],
            "proposals": details[0]["proposals"],
        }
    paired = compact_timing.build(
        [{"arm": m["preflight"]["condition"], "timed": m["timed"]} for m in d["runs"]],
        labels,
        "AB",
    )["B"]
    gain = common.compare(result["A"]["pooled"]["all"], result["B"]["pooled"]["all"])
    ev.check(
        abs(paired["gain_pct"] - gain["wall_seconds"]) < 1e-9
        and paired["groups"] == 350,
        "Pooled speed",
    )
    return {"results": result, "paired": paired, "gain_pct": gain}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    common.q.args(p)
    p.add_argument("folder", nargs="?", type=Path, default=OUT)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    refs = common.references(a, PROFILE)
    oracle, test, answers = [
        ev.read(a.folder / name)
        for name in ("oracle.json", "tables.json", "answers.json")
    ]
    summary = audit_tables(test, refs, oracle, a.git)
    summary.update(audit_answers(answers, refs, oracle, test, a.git))
    dst = a.folder / "summary.json"
    raw = json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if a.write:
        dst.write_text(raw)
    ev.check(dst.read_text() == raw, "Stale embedding summary")
    print(summary["sizes"], summary["paired"])


if __name__ == "__main__":
    main()
