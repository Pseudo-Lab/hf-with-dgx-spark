"""Synthetic crossover built from a published trace, including negative controls."""

import copy
import csv
import io

import pytest

import evidence as ev
import h16_check as h


def fixture():
    control = ev.read(ev.OUT / "hybrid.json")
    control["storage"] = h.budgets.parity_storage(3, 0, 120)
    control["model_bytes"] = control["storage"]["model_bytes"] + 280
    natural = ev.read(ev.OUT / "hybrid-answers.json")
    rows = []
    for first, answer in zip(
        control["quality"]["kmmlu"], natural["answers"], strict=True
    ):
        rows.append(
            {
                **{
                    k: first[k]
                    for k in ("subject", "row", "ids_sha256", "logits_sha256")
                },
                "tokens": len(answer["output"]),
                "output_sha256": ev.fingerprint(answer["output"]),
            }
        )
    runs = []
    for i, key in enumerate(h.ORDER):
        row = {
            "method": key,
            "index": i,
            "traces_sha256": ev.fingerprint(control["traces"]),
            "calls": [] if key == "A" else ["ph_up", "ph_down"] * 40,
            "draft_bytes": 4096 if key == "D" else 0,
            "storage": h.layout(control, key != "A"),
            "load_s": 0.2,
            "prepare_s": 0.1,
            "capture_s": 0.5,
            "timing": copy.deepcopy(control["timing"]),
        }
        if key == "D":
            row["draft_s"] = 0.12
        if i == h.ORDER.index(key):
            row.update(
                answers=copy.deepcopy(rows),
                quality_sha256=ev.fingerprint(control["quality"]),
            )
            if key == "B":
                row.update(before=["a" * 64] * 80, after=["a" * 64] * 80)
        for name, case in row["timing"]["cases"].items():
            for sample in case["samples"]:
                n = sample["output_tokens"]
                ref = control["traces"][name]
                cache = copy.deepcopy(ref["cache"])
                size = case["prompt_tokens"] + n - 1
                for kind in ("keys", "values"):
                    cache[kind]["elements"] = 5120 * size
                cache["groups"]["elements"] = 1280 * ((size + 3) // 4)
                sample.update(output=ev.fingerprint(ref["output"][:n]), state=cache)
                if key == "D":
                    sample.update(
                        checked=[[1, 0, n - 1]],
                        drafted=[[1, 1, n - 1]],
                        matched=[n - 1] + [0] * 7,
                        single_steps=0,
                    )
        runs.append(row)
    return runs, control, natural


def test_crossover():
    runs, control, natural = fixture()
    h.partial(runs, control, natural)
    output = list(csv.DictReader(io.StringIO(h.summary(runs))))
    assert (
        len(output) == 16 and [r["method"] for r in output] == ["A", "B", "C", "D"] * 4
    )
    assert all(
        int(r["samples"]) == 6
        and float(r["versus_previous"]) == float(r["versus_a"]) == 1
        for r in output
    )
    assert all(
        float(r["first_order_median"]) == float(r["reverse_order_median"])
        for r in output
    )
    assert runs[0]["storage"]["experts"] == 15_655_567_360
    for path, value in (
        ((1, "calls", 7), "ph_up"),
        ((1, "after", 79), "b" * 64),
        ((2, "storage", "fragments"), 79),
        ((3, "draft_bytes"), 4097),
        ((2, "answers", 3, "logits_sha256"), "e" * 64),
        ((3, "quality_sha256"), "a" * 64),
        ((6, "method"), "A"),
        ((4, "timing", "cases", "short", "samples", 0, "drafted", 0, 2), 2),
        (
            (7, "timing", "cases", "code", "samples", 5, "state", "tail", "sha256"),
            "f" * 64,
        ),
        ((7, "timing", "cases", "short", "samples", 0, "output"), "f" * 64),
    ):
        bad = copy.deepcopy(runs)
        dst = bad
        for entry in path[:-1]:
            dst = dst[entry]
        dst[path[-1]] = value
        with pytest.raises(ValueError):
            h.partial(bad, control, natural)
