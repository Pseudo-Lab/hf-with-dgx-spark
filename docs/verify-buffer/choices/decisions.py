"""Validate the #1124 control matrix using only the standard library."""

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "compat"))
sys.path.insert(0, str(HERE.parent / "cost"))

import audit as cost
import verify as prior

require = cost.require

CONTROLS = (
    "wrap_prior",
    "wrap_ref",
    "same_object",
    "strided",
    "separate_result",
    "no_initial",
    "disjoint",
    "interleaved",
    "ambiguous",
    "copied_ref",
)
INPUTS = {
    "compat/verify.py": "ef573a2ff4f4125a88f9931a04c54b398071775d765b4b0a08d8b8dd562fc7c8",
    "compat/compat.py": "1a8271f72ebb67668f76e1d1f7f41107864d7d92982126e1975ad1fc9a8fa6c9",
    "cost/measure.py": "7e7646832a87df47fb08bc7b941c6c869e93b795dea4033ea6f165b168d693d7",
    "cost/audit.py": "b2c8fb92c195d5901e69f47698b038222e657e351e5ba61f556eaa4fb1b5892a",
}
SOURCE = {
    "base": cost.SOURCES["original"],
    "runner": "9064cc956db7c831090135f5f9ce2b2fe138451d5a6a3031b67cae6a932d1a67",
    "patch": "46e46079111debe66198757d3fb73a93f00b5652d36170da02e912346c74659b",
    "migration": "3cebdcf2a98a6a23ebb24713fc8fef26c257f437aa6de9b141386d4ff91d37f2",
    "candidate": "b178c68b4415a74e57f7fcf32f2c577081105da93fce5b9090a96b760beec3cd",
    "explicit": "9dd74d055b22a81af650f0a2b4c7a42cbee7573099d6c37226e295897c12b1de",
}


def expected():
    for name in CONTROLS:
        for wrong in (False, True):
            ideal = "reject" if wrong else "pass"
            original = (
                ideal
                if name in ("separate_result", "no_initial", "disjoint", "interleaved")
                else "pass"
            )
            guess = ideal
            if name in ("interleaved", "ambiguous"):
                guess = "reject"
            if name == "copied_ref":
                guess = "pass"
            yield [name, wrong, original, guess, ideal]


def audit(doc, device):
    require(device in ("cpu", "cuda"), "Invalid device")
    for name, sha in INPUTS.items():
        require(cost.fingerprint(HERE.parent / name) == sha, "Support script changed")
    for path, key in (
        ("probe.py", "runner"),
        ("candidate.diff", "patch"),
        ("explicit.diff", "migration"),
    ):
        require(
            cost.fingerprint(HERE / path) == SOURCE[key], "Changed collector or patch"
        )
    for key, value in SOURCE.items():
        require(doc[key] == value, "Different CLI")
    gpu = device == "cuda"
    require(
        doc["device"] == device
        and doc["torch"] == ("2.14.1+cu130" if gpu else "2.14.1+cpu"),
        "Unexpected environment",
    )
    require(
        cost.digest(doc["checks"]) == cost.digest(list(expected())),
        "Unexpected verdict, order, or missing pair",
    )
    for mode in ("candidate", "explicit"):
        if gpu:
            require(mode + "_public" not in doc, "Public scripts are CPU controls")
        else:
            rows = [
                [mode, key, wrong, info, "reject" if wrong else "pass"]
                for version, key, wrong, info, _ in prior.expected()
                if version == "original"
            ]
            require(
                cost.digest(doc[mode + "_public"]) == cost.digest(rows),
                "Missing public workload or classification",
            )
        trials = [(k, g) for v, k, g in cost.trials(device) if v == "snapshot"]
        for (kind, graph), row in zip(trials, doc[mode + "_trace"], strict=True):
            require(row["source"] == mode, "Wrong candidate")
            cost.trace({**row, "source": "snapshot"}, device, "snapshot", kind, graph)
    assembly = [
        {
            "graph": graph,
            "verified": active,
            "output_calls": int(active),
            "start": ["benchmark", "output", "reference"] if active else ["benchmark"],
        }
        for graph in ([False, True] if gpu else [False])
        for active in (False, True)
    ]
    require(
        cost.digest(doc["assembly"]) == cost.digest(assembly),
        "Output hook called during timing or unchecked case",
    )
    return [sum(row[j] == row[-1] for row in doc["checks"]) for j in range(2, 5)]


def rollout_rows(mode):
    for name in prior.PUBLISHED:
        prefix = "routing_" if "triton" in name else ""
        for size in ("base", "large"):
            for hook in (False, True):
                for wrong in (False, True):
                    verdict = "reject" if wrong else "pass"
                    if mode == "explicit" and not hook:
                        verdict = "missing" if name == "rotary" else "reject"
                    calls = int(mode == "explicit" and hook)
                    yield [name, prefix + size, wrong, hook, calls, verdict]


def rollout(doc, release):
    script = "30a7dfcba6b660522f962c5e96005c5d61b55704b540fb274f20ced28c39e615"
    require(cost.fingerprint(HERE / "rollout.py") == script, "Changed rollout")
    modes = ("release",) if release else ("development", "explicit")
    cli = "a5359c855940c071854a2c82454b8bf93a5c61ebaebe23953a6ea98af5ac2cf4"
    expected = {
        "runner": cli if release else SOURCE["base"],
        "script": script,
        "probe": SOURCE["runner"],
        "compat": INPUTS["compat/compat.py"],
        "torch": "2.14.1+cpu",
        "results": {v: list(rollout_rows(v)) for v in modes},
    }
    if not release:
        expected["explicit"] = SOURCE["explicit"]
    require(
        cost.digest(doc) == cost.digest(expected),
        "Changed rollout or adapter call count",
    )
    for mode in modes:
        for hook in (False, True):
            entries = [row for row in doc["results"][mode] if row[3] == hook]
            correct = sum(
                row[-1] == ("reject" if row[2] else "pass") for row in entries
            )
            yield mode, hook, correct, len(entries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-only", action="store_true")
    args = parser.parse_args()
    for name in ("release", "main"):
        result = json.loads((HERE / (name + ".json")).read_bytes())
        for mode, hook, correct, total in rollout(result, name == "release"):
            print(mode, "output hook", hook, correct, "/", total)
    for device in ["cpu"] if args.cpu_only else ["cpu", "cuda"]:
        doc = json.loads((HERE / ("eval-" + device + ".json")).read_bytes())
        print(
            device,
            "correct decisions per 20 (baseline, overlap, explicit)",
            audit(doc, device),
        )


if __name__ == "__main__":
    main()
