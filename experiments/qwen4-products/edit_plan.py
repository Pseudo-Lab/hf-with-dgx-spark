"""Frozen matched inputs and within-process order for GB10 code-edit replay."""

import hashlib
import json
from pathlib import Path

import tasks

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT / "reports/qwen4-gb10/gb10-01"
PROFILES = ("w3", "bf16", "channel4")
RULES = ("answer", "prompt", "code")
# A single target and the same graph pool in each process. C4 has no
# 1024-position preset. Prepare linked verification through 128 for all arms.
FLAGS = {
    "w3": ["--spark-1024", "w3", "--code-lookup"],
    "bf16": ["--spark-1024", "bf16", "--code-lookup"],
    "channel4": [
        "--engine",
        "stream",
        "--capacity",
        "32768",
        "--rust-int8-mtp7",
        "--mtp-thresholds",
        "0.33",
        "0.60",
        "--draft-ko-prefix",
        "65536",
        "--rust-shortlist",
        "--expert-tile",
        "32",
        "--attn-tile",
        "32",
        "--linked-layout",
        "quad",
        "--linked-state",
        "--linked-qsa",
        "--qsa-fixed",
        "8",
        "--linked-vocab128",
        "--device-preflight",
        "--rust-mixer",
        "--code-lookup",
    ],
}
CATEGORIES = ("first", "change", "repair", "handoff")
LIMITS = {"w3": 1024, "bf16": 1024, "channel4": 128}


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_bytes())


def digest(x):
    return hashlib.sha256(
        json.dumps(x, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    ).hexdigest()


def pairs():
    return [(case, k) for case in tasks.CASES for k in CATEGORIES[:3]] + [
        (case, "handoff") for case in tasks.CASES
    ]


def order():
    """Every request sees each policy twice. Mirror policy and task order."""
    front = []
    for i in range(len(pairs())):
        p = (i + i // 3) % len(RULES)
        front.extend((i, t) for t in RULES[p:] + RULES[:p])
    return front + front[::-1]


def proof_order():
    return [(i, r) for r in RULES for i in range(len(pairs()))]


def fixtures(profile, source, updates):
    check(profile in PROFILES, "Unknown profile")
    gold = "native" if profile == "bf16" else profile + "-scalar"
    logs = {}
    for root in (source, updates):
        for arm in (profile, gold):
            item = read(root / arm / "run.json")
            check(
                item["finished"]
                and item["revision"] == tasks.REV
                and item["arm"] == arm,
                "Incomplete source run",
            )
            logs[root, arm] = item
        check(
            logs[root, gold]["cache_sha256"] == logs[root, profile]["cache_sha256"],
            "Mismatched reference weights",
        )
    inputs = []
    for i, (case, kind) in enumerate(pairs()):
        change = kind == "handoff"
        root = updates if change else source
        offset = i - 9 if change else i
        turn = 0 if change else i % 3 + 1
        path = root / profile / case
        if turn:
            path = path / f"r{turn}"
        r = logs[root, profile]["attempts"][offset]
        g = logs[root, gold]["attempts"][offset]
        raw = (path / "tokens.json").read_bytes()
        check(
            all(x["case"] == case and x.get("turn", 0) == turn for x in (r, g))
            and r["raw"] == tasks.digest(raw)
            and r["proof"] == g["proof"],
            "Unmatched source proof",
        )
        d = json.loads(raw)
        check(
            d["case"] == case
            and d.get("turn", 0) == turn
            and d["cache"] == g["proof"]["cache"]
            and d["response"] == tasks.digest((path / "response.txt").read_bytes()),
            "Changed delivered file",
        )
        check(
            g["proof"]["output"] == tasks.digest(json.dumps(d["output_ids"]).encode()),
            "Wrong generated IDs",
        )
        inputs.append(
            {
                "case": case,
                "kind": kind,
                "raw": r["raw"],
                "prompt": d["input_ids"],
                "ids": d["output_ids"],
                "gold": g["proof"],
            }
        )
    return inputs, logs[source, profile]["cache_sha256"]


def set_rule(runner, profile, rule):
    check(rule in RULES and profile in PROFILES, "Unknown proposal policy")
    long = profile != "channel4"
    # Use the same captured graphs and other options for all three rules.
    # C4's linked graphs are also available to the answer-only suffix method.
    runner.enable_suffix(
        wide=True,
        series=True,
        double=True,
        quad=True,
        octet=True,
        periodic=long,
        count_hint=long,
        prompt_lookup=rule != "answer",
        code_lookup=rule == "code",
    )


def dimensions(query):
    return {
        "case": query["case"],
        "kind": query["kind"],
        "raw": query["raw"],
        "prompt": len(query["prompt"]),
        "tokens": len(query["ids"]),
    }
