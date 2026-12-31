"""Recheck the fixed subject draw and all four natural-stop Qwen4 implementations."""

import argparse
import json
import math
from pathlib import Path

import compact_mtp_check as mtp
import context_check as context
import evidence as ev
import new_subjects as sample
import pair_model_check as parity
import radix_model_check as packet
import retrieval_check
import search_check
import subject_effects as effects

SOURCES = (
    packet.SOURCES
    | parity.SOURCES
    | parity.extra("sign128")
    | {
        "new_subjects.py",
        "subject_effects.py",
        "subject_run.py",
        "subject_check.py",
        "compact_mtp_run.py",
        "compact_mtp_check.py",
        "context_check.py",
        "public_original.py",
        "quality.py",
        "grading.py",
        "holdout.py",
        "benchmark_model.py",
        "record.py",
        "expert_model_run.py",
        "torch-ext/gb10_qwen4_lowbit/stream.py",
        "torch-ext/gb10_qwen4_lowbit/dense.py",
        "torch-ext/gb10_qwen4_lowbit/moe.py",
        "torch-ext/gb10_qwen4_lowbit/target.py",
        "torch-ext/gb10_qwen4_lowbit/loader.py",
        "torch-ext/gb10_qwen4_lowbit/draft.py",
    }
)
LETTERS = tuple("ABCD")
OTHER = LETTERS + ("other",)


def policy(arm):
    ev.check(arm in sample.ARMS, "Unknown model")
    if arm == "reference":
        return {"engine": "transformers", "attention": "sdpa", "experts": "auto"}
    dense = arm == "lossless"
    draft = context.policy(context.DENSE if dense else context.PACKED)
    return {
        "engine": "stream",
        "capacity": sample.CAPACITY,
        "depth": 7,
        "projection": [8, 4],
        "adaptive": True,
        "draft": draft,
        "layout": mtp.layout(draft["ko_prefix"]),
        "settings": {
            "rust_gate_kv": True,
            "rust_delta": True,
            "rust_int8": not dense,
            "rust_ple": True,
        },
        "suffix": {"wide": True, "series": True},
        "single_table": arm == "packet",
    }


def tag(arm):
    return {"parity": "packed3", "packet": "packet2"}[arm]


def anchor(inputs, arm):
    if arm not in ("parity", "packet"):
        return None
    folder = (
        "sign128-model/model3.json" if arm == "parity" else "radix-model/packet2.json"
    )
    d = ev.read(inputs / folder)
    ev.check(
        d["verified"]
        == ev.fingerprint({k: v for k, v in d.items() if k != "verified"}),
        "Altered model anchor",
    )
    ev.check(
        (d.get("scheme") == "sign128" and d["bits"] == 3)
        if arm == "parity"
        else d.get("arm") == "packet2",
        "Wrong model anchor",
    )
    return d


def payload(d, arm):
    mode = tag(arm)
    matrix = d["matrices"]
    ev.check(len(matrix) == 80, "Missing expert matrices")
    return [
        [a["layer"], a["side"], a["input"], a["canonical"], a["stores"][mode]["sha256"]]
        for a in matrix
    ]


def conversion(d, inputs, arm, git):
    original = anchor(inputs, arm)
    if original is None:
        ev.check(
            d["anchor"] is None and d["model_bytes"] is None and not d["decode"],
            "Unexpected expert conversion",
        )
        return
    ev.check(
        original["verified"] == d["anchor"]
        and original["source"] == d["source"]
        and original["fit"] == d["fit"]
        and payload(d, arm) == payload(original, arm),
        "Different checkpoint or expert bytes",
    )
    if arm == "parity":
        refs, _ = parity.references(inputs, git, 3, scheme="sign128")
        row = parity.item(refs[4], 3, "sign128")
        ev.check(
            d["bits"] == 3
            and d["source"] == refs[3]
            and d["fit"] == refs[4]["verified"],
            "Different parity fit",
        )
        parity.lane.matrices(
            d, refs[-1], compact_only=True, expected_sample=row["words"], sign128=True
        )
        size = parity.size(tag(arm), scheme="sign128")
    else:
        refs = packet.references(inputs, git)
        ev.check(
            d["bits"] == 2
            and d["source"] == refs[0][3]
            and d["fit"] == refs[0][4]["verified"],
            "Different packet fit",
        )
        packet.conversion(d, refs, "packet2")
        size = packet.storage(refs[4], "packet2", tag(arm))["bytes"]
    ev.check(d["model_bytes"] == size and d["peak"] >= size, "Unexpected model size")
    ev.check(d["decode"] == expected_graphs(arm), "Different expert dispatch")


def expected_graphs(arm):
    # One serial graph and eight MTP graphs (2..8, 16 positions).
    if arm == "packet":
        return {
            f"radix84_{kind}{side}": n
            for side in ("up", "down")
            for kind, n in (("token_", 40), ("", 320))
        }
    if arm == "parity":
        return {"sign128_31_up": 360, "sign128_31_down": 360}
    return {}


def validate_row(row, timed, item, gold=None):
    _, _, size, h = item
    ev.check(
        row["input"] == timed["input"] == h
        and row["output"] == timed["output"]
        and row["tokens"] == timed["tokens"]
        and row["eos"] is timed["eos"],
        "Different timed input or generation",
    )
    for k in ("input", "output", "logits"):
        ev.sha(row[k])
    n = row["tokens"]
    ev.check(
        type(n) is int
        and 1 <= n <= sample.LIMIT
        and type(timed["tokens"]) is int
        and type(row["eos"]) is bool
        and (n == sample.LIMIT or row["eos"]),
        "Unexpected stop",
    )
    ev.check(
        all(type(timed[k]) is int for k in ("first", "last", "total"))
        and 0 < timed["first"] <= timed["last"] <= timed["total"]
        and (timed["last"] == timed["first"]) == (n == 1),
        "Invalid clocks",
    )
    ev.check(
        len(row["letters"]) == 4
        and all(type(v) is float and math.isfinite(v) for v in row["letters"]),
        "Invalid first-token logits",
    )
    best = LETTERS[max(range(4), key=row["letters"].__getitem__)]
    ev.check(
        row["choice"] == best
        and row["first"] in (best, "other")
        and row["letter"] in OTHER,
        "Invalid emitted letter or option rank",
    )
    keys = {"letter": "correct", "choice": "choice_correct", "first": "first_correct"}
    possible = set(LETTERS)
    for name, field in keys.items():
        ok = row[field]
        ev.check(type(ok) is bool, "Expected a Boolean grade")
        if ok:
            possible.intersection_update({row[name]})
        else:
            possible.discard(row[name])
    ev.check(
        possible and (gold is None or gold in possible),
        "Grades do not match the same answer key",
    )
    return ev.cache_size(row["cache"], size + n - 1), possible


def audit(d, inputs, arm, items, git, *, gold=None):
    retrieval_check.provenance(
        d,
        ev.read(inputs / "lowbit/reference.json"),
        SOURCES,
        git,
        builds=search_check.BUILDS,
    )
    cfg = policy(arm)
    ev.check(
        d["route"] == arm
        and d["selection"] == sample.DIGEST
        and d["settings"] == cfg
        and type(d["peak"]) is int
        and d["peak"] > 0,
        "Changed method or input selection",
    )
    conversion(d, inputs, arm, git)
    ev.check(
        len(d["proof"]) == len(d["timed"]) == len(items) == sample.COUNT,
        "Missing proof or timed requests",
    )
    states = 0
    keys = []
    for i, (r, t, item) in enumerate(zip(d["proof"], d["timed"], items, strict=True)):
        count, possible = validate_row(r, t, item, None if gold is None else gold[i])
        states += count
        keys.append(possible)
    return states, keys


def paired(reference, current, *, lossless=False):
    ev.check(len(reference) == len(current), "Missing paired output")
    for i, (a, b) in enumerate(zip(reference, current, strict=True)):
        ev.check(a["input"] == b["input"], "Mismatched prompts")
        if lossless:
            ev.check(a == b, f"BF16 token, logit, score or cache mismatch at {i}")
        if a["output"] == b["output"]:
            ev.check(
                all(
                    a[k] == b[k]
                    for k in (
                        "tokens",
                        "eos",
                        "first",
                        "letter",
                        "first_correct",
                        "correct",
                    )
                ),
                "Same text scored differently",
            )
        if a["logits"] == b["logits"]:
            ev.check(
                all(a[k] == b[k] for k in a if k != "cache"),
                "Same logits but different scores or text",
            )


def report(root, folder, git, labels=False):
    plan = ev.read(sample.PLAN)
    items = sample.validate(plan)
    key = None
    if labels:
        cases = list(sample.cases())
        key = [a[4] for a in cases]
        ev.check(
            ev.fingerprint(key) == plan["key"]
            and ev.fingerprint([a[3] for a in cases]) == plan["prompts"],
            "Source questions or labels changed",
        )
    arms = {}
    counts = {}
    possibilities = [set(LETTERS) for _ in items]
    for arm in sample.ARMS:
        d = ev.read(folder / (arm + ".json"))
        count, keys = audit(d, root, arm, items, git, gold=key)
        for possible, matches in zip(possibilities, keys, strict=True):
            possible.intersection_update(matches)
        arms[arm] = d
        counts[arm] = count
        if arm != "reference":
            first = arms["reference"]
            ev.check(
                d["sources"] == first["sources"] and d["build"] == first["build"],
                "Mismatched binaries",
            )
            paired(first["proof"], d["proof"], lossless=arm == "lossless")
    ev.check(all(possibilities), "Inconsistent grades between models")
    result = effects.study(arms)
    for k, v in result["arms"].items():
        v.update(
            cache_elements=counts[k],
            fp32_logits=ev.V * v["rates"]["tokens"],
            bytes=arms[k]["model_bytes"],
        )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=sample.OUT)
    p.add_argument("--inputs", type=Path, default=sample.OUT.parent)
    p.add_argument("--git", action="store_true")
    p.add_argument(
        "--labels",
        action="store_true",
        help="Regrade with the cached, pinned CSV files",
    )
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    result = report(a.inputs, a.folder, a.git, a.labels)
    dest = a.folder / "summary.json"
    if a.write:
        dest.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    ev.check(ev.read(dest) == result, "Outdated subject results")
    for k, v in result["arms"].items():
        print(k, v["answers"]["correct"], v["rates"]["seconds"], v.get("holm_p"))
