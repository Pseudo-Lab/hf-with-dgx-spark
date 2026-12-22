"""Check QSA signed-zero regressions, all sparse layers and autoregressive traces."""

import argparse
import json
from pathlib import Path

import evidence as ev
import expert_rows_check as prior
import pipelined_qsa_check as stage
import retrieval_check
import search_check
import summarize

OUT = ev.OUT.parent / "qsa-zero"
SOURCES = stage.SOURCES | {"qsa_zero_check.py", "qsa_zero_run.py"}
OLD = "3ea1b809f5583bb6261649f02ac9edc449ad98f6"
OLD_PTX = "e68aedc648f6956121e4265881e700d2ff55dc9a31bd5a04264cad394a815dec"
PTX = "kernels/gb10-qwen4-attention/torch-ext/gb10_qwen4_attention/device.ptx"
NAMES = ("attend", "attend_prefetch", "attend_tail")
LAYERS = tuple(range(3, 40, 4))
SEED = 391
CUT = 128
PROMPTS = stage.PROMPTS
args = stage.args
references = stage.references
CASES = (
    (2049, "normal"),
    (2176, "empty"),
    (2177, "negative"),
    (3969, "step"),
    (4096, "normal"),
    (2433, "tiny"),
    (3021, "signed"),
    *(
        (n, mode)
        for n in (2049, 2176, 2433, 3199, 4096, 4225, 8192)
        for mode in ("tiny", "min", "tiny2", "uniform", "min2", "vneg", "sparse")
    ),
)


def boundary(tests):
    count = {k: 0 for k in NAMES}
    cases = {k: 0 for k in NAMES}
    for (n, mode), row in zip(CASES, tests, strict=True):
        ev.check(
            row["length"] == n and row["mode"] == mode and len(row["input"]) == 4,
            "Changed stress input",
        )
        ev.sha(row["sdpa"])
        for digest in row["input"]:
            ev.sha(digest)
        for group in ("before", "after"):
            ev.check(set(row[group]) == set(NAMES), "Missing branch")
            for k, item in row[group].items():
                diff = item["mismatches"]
                ev.sha(item["digest"])
                ev.check(
                    type(diff) is int
                    and 0 <= diff <= n * 4096
                    and (diff == 0) == (item["digest"] == row["sdpa"]),
                    "Wrong mismatch count",
                )
                if group == "after":
                    ev.check(diff == 0, "Unexpected QSA zero sign")
                else:
                    count[k] += diff
                    cases[k] += int(diff > 0)
        ev.check(
            row["before"]["attend"] == row["before"]["attend_prefetch"]
            and row["before"]["attend_tail"]["mismatches"]
            <= row["before"]["attend"]["mismatches"],
            "Unexpected baseline",
        )
    ev.check(
        count["attend"] == 7406 and cases["attend"] == 22 and count["attend_tail"] > 0,
        "Missing pinned counterexample",
    )
    return {
        "different_inputs": cases,
        "mismatches": count,
        "fixed": dict.fromkeys(NAMES, 0),
        "tests": len(tests),
        "output_values": sum(n * 4096 for n, _ in CASES),
    }


def trial(key, case, ctrl):
    n = int(key)
    ev.check(
        case["input"] == ctrl["input"]
        and set(case["passes"]) == {"plain", "pipelined"},
        "Changed inputs or passes",
    )
    for index, op in zip(LAYERS, case["operators"], strict=True):
        ev.sha(op["sdpa"])
        ev.check(
            op["layer"] == index and op["plain"] == op["sdpa"] == op["pipelined"],
            "Changed QSA output",
        )
    for tag, row in case["passes"].items():
        ev.check(
            row["proof"] == ctrl["proof"]
            and row["scan"] == {"delta_scan": 30}
            and row["qsa"] == ({"attend_prefetch": 10} if tag == "pipelined" else {}),
            "Different output, cache or dispatch",
        )
    return {
        "qsa_values": n * 4096 * len(LAYERS),
        "cache": prior.proof(ctrl["proof"], n),
    }


def audit(d, refs, ctrl, profile, git):
    retrieval_check.provenance(d, refs[0], SOURCES, git, builds=search_check.BUILDS)
    ev.check(
        d["profile"] == profile
        and d["settings"] == prior.settings(profile)
        and d["steps"] == prior.STEPS
        and d["corpus"] == prior.CORPUS
        and d["model_cache"] == refs[3]
        and d["control"] == ev.fingerprint(ctrl)
        and list(d["cases"]) == list(PROMPTS)
        and len({b["kernel"]["commit"] for b in d["build"].values()}) == 1,
        "Different configuration, inputs, checkpoint or build",
    )
    results = {k: trial(k, v, ctrl[k]) for k, v in d["cases"].items()}
    result = {
        "by_length": results,
        "layers": len(results) * len(LAYERS),
        "qsa_values": sum(v["qsa_values"] for v in results.values()),
        "cache": sum(v["cache"] for v in results.values()),
        "generated": len(results) * prior.STEPS,
        "logits": len(results) * prior.STEPS * ev.V,
    }
    if profile == "channel4":
        result["synthetic"] = boundary(d["boundary"])
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    args(p)
    p.add_argument("folder", type=Path, nargs="?", default=OUT)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    if a.git:
        ev.check(
            summarize.historical(OLD, ev.ROOT / PTX) == OLD_PTX,
            "Different original build",
        )
    outputs = {}
    build = None
    for profile in prior.PROFILES:
        d = ev.read(a.folder / (profile + ".json"))
        outputs[profile] = audit(d, *references(a, profile), profile, a.git)
        if not build:
            build = d["build"]
        ev.check(build == d["build"], "Different packages")
        print(profile, outputs[profile]["layers"], outputs[profile]["logits"])
    file = a.folder / "summary.json"
    s = json.dumps(outputs, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if a.write:
        file.write_text(s)
    ev.check(file.read_text() == s, "Stale QSA sign checks")


if __name__ == "__main__":
    main()
