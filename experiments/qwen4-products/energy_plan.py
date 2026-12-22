"""Fixed energy workloads. No generation, model or GPU imports needed."""

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT / "reports/qwen4-gb10/gb10-01"
FIRST = "03bda930962613391d65ff32ac9f4dc69599fc38"
PEER = "a8f2459236dedc3c00c51079ea242b6427e3ae98"
UPDATES = "09e06fba0c9f154cec6176eeabd228334b7ea40f"
EDITS = "b4284b4939bf6b1f35a502703a17df4e85ca98b5"
APPS = ("bench", "trip", "stock")
BASELINE = ("bf16", "w3", "channel4", "sparkles", "hibana", "native")
PROCESSES = (*BASELINE, "edit-w3", "edit-bf16", "edit-channel4")
RULES = ("answer", "prompt", "code")
STUDY = (
    "energy_meter.py",
    "energy_plan.py",
    "run_energy.py",
    "energy-plan.md",
    "test_energy.py",
)


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def sha(data):
    return hashlib.sha256(data).hexdigest()


def revision(p):
    check(p in PROCESSES, "Unknown process")
    if p.startswith("edit-"):
        return EDITS
    return PEER if p == "hibana" else FIRST


def order(p):
    check(p in PROCESSES, "Unknown process")
    if p in BASELINE:
        forward = [(case, "original") for case in APPS]
    else:
        forward = []
        for n, case in enumerate(APPS):
            forward.extend((case, r) for r in RULES[n:] + RULES[:n])
    return forward + forward[::-1]


def difference(expected, actual):
    return [
        k
        for k in ("input_ids", "output_ids", "cache", "response")
        if expected[k] != actual[k]
    ]


ENV = (
    "model",
    "revision",
    "commit",
    "arm",
    "gpu",
    "driver",
    "sm",
    "seed",
    "python",
    "cuda",
    "torch",
    "transformers",
    "flags",
    "limit",
    "warm_tokens",
    "warm_input",
    "cache_sha256",
    "build",
    "peer",
    "draft",
    "pack",
    "files",
)


def identity(report):
    item = {k: report.get(k) for k in ENV}
    check(
        item["gpu"] == "NVIDIA GB10"
        and item["sm"] == [12, 1]
        and item["limit"] == 6144
        and item["warm_tokens"] == 32,
        "Wrong engine or warmup",
    )
    return item


def cases(proc, root, edits):
    name = proc.removeprefix("edit-")
    log = read(root / name / "run.json")
    check(
        log["study"] == UPDATES
        and log["arm"] == name
        and log["finished"]
        and len(log["attempts"]) == 3,
        "Need the three completed fixes",
    )
    edition = proc not in BASELINE
    prior = read(edits / (name + ".json")) if edition else log
    check(
        prior["commit"] == revision(proc)
        and prior["finished"]
        and prior["cache_sha256"] == log["cache_sha256"]
        and prior["arm"] == name,
        "Engine provenance",
    )
    batch = {}
    for i, (app, item) in enumerate(zip(APPS, log["attempts"], strict=True)):
        src = root / name / app
        raw = (src / "tokens.json").read_bytes()
        d = json.loads(raw)
        check(
            sha(raw) == item["raw"]
            and app == item["case"] == d["case"]
            and sha((src / "response.txt").read_bytes()) == d["response"],
            "Old response does not match",
        )
        traces = {}
        if edition:
            check(
                prior["inputs"][i + 9]["raw"] == item["raw"],
                "Different update for edit study",
            )
            for rule in RULES:
                (proof,) = [
                    x
                    for x in prior["proofs"]
                    if x["index"] == i + 9 and x["rule"] == rule
                ]
                signatures = [
                    x["trace"]
                    for x in prior["timed"]
                    if x["index"] == i + 9 and x["rule"] == rule
                ]
                check(
                    proof["proof"] == item["proof"]
                    and len(signatures) == 2
                    and signatures[0] == signatures[1],
                    "Inconsistent proposal history",
                )
                traces[rule] = signatures[0]
        batch[app] = {"source": item["raw"], "data": d, "traces": traces}
    return identity(prior), batch


def digest(data):
    return sha(
        json.dumps(
            data, sort_keys=True, allow_nan=False, separators=(",", ":")
        ).encode()
    )
