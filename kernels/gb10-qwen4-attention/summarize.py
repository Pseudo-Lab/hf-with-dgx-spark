"""Recompute the published checks and paired summaries with Python 3.12 only."""

import argparse
import hashlib
import json
import math
import statistics as stats
from pathlib import Path

from record_checks.batches import (
    appended,
    batches,
    continuation,
    expert_replay,
    long_context,
)
from record_checks.common import BASE, model_settings, read, require, verify_environment
from record_checks.effects import batch_effect
from record_checks.generation import (
    graph_setup,
    long_answers,
    quality,
    sampled,
    standalone,
    timings,
    traces,
)
from record_checks.operators import operators

RAW = (
    "operators.json",
    "model.json",
    "trace.json",
    "wide.json",
    "samples.json",
    "setup.json",
    "timings.json",
    "sustained.json",
    "quality.json",
    "exam.jsonl",
    "structured.json",
    "long.json",
    "standalone.json",
    "batches.json",
    "context.json",
    "batch_effect.json",
)


HISTORY = (
    "generation.json",
    "quality/answers.json",
    "quality/kmmlu.jsonl",
    "quality/checks.jsonl",
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(root):
    model = read(root / "model.json")
    ops = read(root / "operators.json")
    history = read(BASE / "generation.json")
    require(
        model["revision"] == history["revision"] and model["model"] == history["model"],
        "Checkpoint",
    )
    model_settings(model)
    verify_environment(model, ops["environment"], seed=741)
    extra = {}
    for name in ("batch_effect", "context"):
        entry = read(root / (name + ".json"))
        script = "long_context.py" if name == "context" else "batch_effect.py"
        require(
            entry["script_sha256"] == digest(Path(__file__).with_name(script)),
            f"Supplementary experiment script changed: {script}",
        )
        extra[name] = entry
    batches_raw = read(root / "batches.json")
    traces_raw = read(root / "trace.json")
    traces_raw["wide"] = read(root / "wide.json")
    short = read(root / "timings.json")
    sustained = read(root / "sustained.json")
    for name, case in sustained.items():
        ids = case["ids"]
        require(
            len(ids) == 128 and ids[:32] == traces_raw[name]["runs"]["baseline"]["ids"],
            "Sustained baseline",
        )
    setup = read(root / "setup.json")
    for mode in ("suite", "graph"):
        samples = setup[mode]["samples_ms"]
        require(
            len(samples) == 6
            and all(math.isfinite(t) and t > 0 for t in samples)
            and stats.median(samples[1:]) == setup[mode]["warm_median_ms"],
            mode,
        )
    return {
        "model": model["model"],
        "revision": model["revision"],
        "git": model["git"],
        "builds": {
            name: model[name]["kernel"]["commit"] for name in ("kernel", "single")
        },
        "operators": operators(ops),
        "batches": batches(batches_raw, model),
        "batch_effect": batch_effect(
            extra["batch_effect"],
            model,
            batches_raw,
            traces_raw["short"]["runs"]["baseline"]["ids"],
        ),
        "long_context": long_context(extra["context"], model),
        "appended": appended(batches_raw["appended"]),
        "continuation": continuation(batches_raw["continuation"]),
        "expert_replay": expert_replay(batches_raw["expert_replay"]),
        "traces": traces(traces_raw, history["cases"]),
        "sampled_per_candidate": sampled(read(root / "samples.json")),
        "long_per_candidate": long_answers(
            read(root / "long.json"), read(BASE / "quality/answers.json")
        ),
        "quality": quality(root),
        "timings": timings(short, True),
        "sustained": timings(sustained, False),
        "graph_setup": graph_setup(setup, short, sustained),
        "standalone": standalone(read(root / "standalone.json"), traces_raw, model),
        "sha256": {name: digest(root / name) for name in RAW},
        "reference_sha256": {name: digest(BASE / name) for name in HISTORY},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=BASE / "attention")
    parser.add_argument(
        "--write", action="store_true", help="Create the summary for a new run"
    )
    args = parser.parse_args()
    result = summarize(args.folder)
    path = args.folder / "summary.json"
    if args.write:
        path.write_text(
            json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        )
    require(read(path) == result, "Summary or raw file digests changed")
    print("Validated", path)


if __name__ == "__main__":
    main()
