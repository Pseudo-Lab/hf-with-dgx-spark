"""Regrade BiltIQ's pinned Qwen4 logs offline. Never import external programs."""

import argparse
import json
import math
import random
import re
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from statistics import median

import biltiq_weights as weights
import evidence as ev
import holdout

PEERS = ("bf16", "nvfp4")
FILES = {
    "recipe/bench.py": "bd7553f57008e9b3dac9dda567e36136a9657b1593afd51b3b010ad6b13acefa",
    "recipe/source-sha256.json": "29aa9d0fe9c001efe601573ef634e544025a7c458dc825df05671b936f03a45a",
    "evaluation/bf16-results.jsonl": "cbb5aa49ba68a846ee01c252c46e4baf7e329dfefdb15229d75f97bfe0a999aa",
    "evaluation/nvfp4-results.jsonl": "ddb8c3adc03c2da5a19e3d6dca12356ee73f502e08e9883a34c4846921197080",
    "evaluation/paired-outputs.jsonl": "56580d670aae5636704426ae11e6e4cab79db2140a19d528bd12a868ab574b87",
    "evaluation/summary.json": "fe5b3233b4b503a17d3d7b252b600569d6dd6ba5d6915c628013bcc2272d39cc",
    weights.TEMPLATE: weights.SHARED[weights.TEMPLATE],
}
WEIGHTS = "0d352230c7f5c2afd6125bfb26d88299549339233f9fea484b397fc4f3949b62"
INPUTS = "0f27cde75c989750c024fcab8a327fb679efee5a259c76210f88d8590c5a3220"
GSM = [f"gsm8k-{i}" for i in random.Random(20261205).sample(range(1319), 40)]
ORDERS = [f"order-{i}" for i in range(16)]
CHARTS = [f"chart-{i}" for i in range(12)]
SUBSET = GSM + ORDERS
OVERLAP = set(GSM) & {
    f"gsm8k-{i}" for i in random.Random(holdout.SEED).sample(range(1319), 100)
}
FINAL = re.compile(r"####\s*\$?(-?[0-9][0-9,]*(?:\.[0-9]+)?)\s*(?:####)?\s*\.?\s*\Z")
NUMBER = re.compile(r"-?[0-9][0-9,]*(?:\.[0-9]+)?")
CAPACITY = 2048


def limit(case):
    ev.check(case in SUBSET, "Not a text question")
    return 1536 if case in GSM else 100


def string_hash(text):
    return sha256(text.encode()).hexdigest()


def stage(root):
    for name, digest in FILES.items():
        ev.check(
            sha256((root / name).read_bytes()).hexdigest() == digest, "Changed " + name
        )
    weights.manifest(root)
    return [
        json.loads(line)
        for line in (root / "evaluation/paired-outputs.jsonl").read_text().splitlines()
    ]


def inputs(rows):
    actual = [[row["case"], row["prompt_tokens"], row["ids"]] for row in rows]
    ev.check(
        string_hash(json.dumps(actual, separators=(",", ":"))) == INPUTS,
        "Changed rendered user IDs",
    )


def value(s):
    return str(Decimal(s.replace(",", "")))


def assess(case, reply):
    """Save only hashes and grading evidence. Match the published parser."""
    text = reply.strip()
    result = {"text": string_hash(reply)}
    if case in GSM:
        found = FINAL.search(text)
        numbers = NUMBER.findall(text)
        result["final"] = value(found.group(1)) if found else None
        result["last"] = value(numbers[-1]) if numbers else None
    elif case in ORDERS:
        body = re.sub(r"^\x60\x60\x60(?:json)?\s*|\s*\x60\x60\x60$", "", text)
        result["bare"] = body == text
        result["object"] = None
        try:
            order = json.loads(body)
        except (ValueError, RecursionError):
            order = None
        if isinstance(order, dict):
            # Python considers an integral JSON float equal to an integer.
            if type(order.get("units")) is float and order["units"].is_integer():
                order["units"] = int(order["units"])
            try:
                result["object"] = ev.fingerprint(order)
            except ValueError:
                pass
    else:
        ev.check(case in CHARTS, "Unexpected case")
        result["label"] = string_hash(text.rstrip(".").strip())
    return result


def grade(case, answer, gold):
    ev.sha(answer["text"])
    if case in GSM:
        ev.check(set(answer) == {"text", "final", "last"}, "Math keys")
        for s in (answer["final"], answer["last"], gold):
            ev.check(
                s is None
                or (
                    isinstance(s, str)
                    and re.fullmatch(r"-?[0-9]+(?:\.[0-9]+)?(?:E-[0-9]+)?", s)
                    and value(s) == s
                ),
                "Invalid decimal",
            )
        ev.check(
            gold is not None
            and (answer["final"] is None or answer["final"] == answer["last"]),
            "Inconsistent final number",
        )
        return [
            s is not None and Decimal(s) == Decimal(gold)
            for s in (answer["final"], answer["last"])
        ]
    if case in ORDERS:
        ev.sha(gold)
        if answer["object"] is not None:
            ev.sha(answer["object"])
        ev.check(
            set(answer) == {"text", "object", "bare"} and type(answer["bare"]) is bool,
            "Order keys",
        )
        ok = answer["object"] == gold
        return [ok, ok and answer["bare"]]
    ev.check(case in CHARTS, "Unexpected label")
    ev.sha(gold)
    ev.sha(answer["label"])
    return [answer["label"] == gold] * 2


def external(root):
    paired = stage(root)
    totals = ev.read(root / "evaluation/summary.json")
    logs = {
        name: list(
            map(
                json.loads,
                (root / ("evaluation/" + name + "-results.jsonl"))
                .read_text()
                .splitlines(),
            )
        )
        for name in PEERS
    }
    cases = []
    for i, (key, row) in enumerate(zip(SUBSET + CHARTS, paired, strict=True)):
        ev.check(row["case"] == key, "Unexpected order")
        gold = row["expected"]
        label = (
            value(gold)
            if key in GSM
            else ev.fingerprint(gold)
            if key in ORDERS
            else string_hash(gold)
        )
        length = logs["bf16"][i]["prompt_tokens"]
        meta = {
            "case": key,
            "prompt_tokens": length,
            "prompt": string_hash(row["prompt"]["text"]),
            "label": label,
        }
        for name in PEERS:
            point = logs[name][i]
            v = row["outputs"][name]
            n = point["completion_tokens"]
            t = point["seconds"]
            first = point["ttft_s"]
            judged = assess(key, point["answer"])
            scores = grade(key, judged, label)
            ev.check(
                point["case"] == key
                and point["gold"] == gold
                and v["answer"] == point["answer"]
                and point["correct"] is v["correct"] is scores[0],
                "External score mismatch",
            )
            ev.check(
                type(length) is int
                and point["prompt_tokens"] == length
                and point["total_tokens"] == n + length
                and type(n) is int
                and 1 < n
                and 0 < first < t
                and math.isfinite(t)
                and point["completion_tokens_details"]["reasoning_tokens"] == 0,
                "Invalid usage",
            )
            meta[name] = {"tokens": n, "first_s": first, "total_s": t, "answer": judged}
        cases.append(meta)
    for name, values in logs.items():
        rows = [x[name] for x in cases]
        summary = {
            "correct": sum(
                grade(x["case"], x[name]["answer"], x["label"])[0] for x in cases
            ),
            "cases": len(rows),
            "median_ttft_s": round(median(r["first_s"] for r in rows), 3),
            "median_request_s": round(median(r["total_s"] for r in rows), 3),
            "median_decode_tok_s": round(
                median((r["tokens"] - 1) / (r["total_s"] - r["first_s"]) for r in rows),
                2,
            ),
        }
        ev.check(
            len(values) == 68 and totals[name] == summary,
            "Published medians or count differ",
        )
    return {"upstream": weights.RECIPE, "files": FILES, "cases": cases}


def audit(folder):
    w = ev.read(folder / "weights.json")
    ev.check(
        ev.fingerprint(w) == WEIGHTS
        and all(k.startswith("mtp.") for k in w["changes"]),
        "Changed revision evidence",
    )
    data = ev.read(folder / "public.json")
    ev.check(ev.fingerprint(data) == PUBLIC, "Changed public observations")
    return data["cases"][: len(SUBSET)]


PUBLIC = "ecd1687cc3fed39043b60150fbb6cef6b2dfdce03e24662e42193855de455673"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--peer", type=Path)
    a = p.parse_args()
    if a.peer:
        rows = external(a.peer)
        print("public", ev.fingerprint(rows))
        dst = a.folder / "public.json"
        if not dst.exists():
            dst.write_text(json.dumps(rows, sort_keys=True, indent=2) + "\n")
        ev.check(rows == ev.read(dst), "Regraded upstream differs")
    print("Verified", len(audit(a.folder)), "text cases", len(OVERLAP), "overlaps")


if __name__ == "__main__":
    main()
