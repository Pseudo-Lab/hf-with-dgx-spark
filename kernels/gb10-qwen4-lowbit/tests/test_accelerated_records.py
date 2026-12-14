"""CPU-only tests for submitted first-token, corpus, and verifier evidence."""

import copy
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import accelerated_summary as checks
import evidence as ev
import trace_check


def test_accepted_counts_include_bonus_and_unpaired_tail():
    rows = [
        {"matched": [1, 2, 3, 4], "single_steps": 1, "output_tokens": 32},
        {"matched": [0, 1, 0, 1], "single_steps": 2, "output_tokens": 9},
    ]
    result = checks.coverage(rows, 3)
    assert result == {
        "histogram": [1, 3, 3, 5],
        "blocks": 12,
        "single_steps": 3,
        "accepted": 24,
        "proposals": 36,
        "mean_committed": 3,
    }
    for changes in [
        {"matched": [1, 2, 3]},
        {"matched": [True, 2, 3, 4]},
        {"matched": [-1, 3, 3, 4]},
        {"single_steps": 2},
        {"output_tokens": 31},
    ]:
        with pytest.raises(ValueError):
            checks.coverage([dict(rows[0], **changes)], 3)
    checks.coverage([{"matched": [0], "single_steps": 127, "output_tokens": 128}], 0)
    with pytest.raises(ValueError):
        checks.coverage(
            [{"matched": [1], "single_steps": 126, "output_tokens": 128}], 0
        )


def test_public_outputs_must_match_for_one_target():
    data = ev.read(ev.OUT.parent / "community/gguf-q4.json")["public"]
    control = copy.deepcopy(data)
    for row in control["samples"]:
        row["output_sha256"] = row.pop("text_sha256")
    candidate = copy.deepcopy(control)
    assert checks.compare_public(control, candidate, True)["matched"]
    candidate["samples"][0]["output_sha256"] = "1" * 64
    with pytest.raises(ValueError):
        checks.compare_public(control, candidate, True)
    checks.compare_public(control, candidate, False)
    candidate["samples"][2]["ids_sha256"] = "2" * 64
    with pytest.raises(ValueError):
        checks.compare_public(control, candidate, False)


def test_every_kmmlu_id_bound_to_question():
    first = ev.read(ev.OUT / "reference.json")["quality"]["kmmlu"]
    actual = ev.read(ev.OUT / "lossless-plus-answers.json")["answers"]
    rows = [
        {
            "subject": b["subject"],
            "row": b["row"],
            "ids_sha256": a["ids_sha256"],
            "tokens": len(b["output"]),
            "output_sha256": ev.fingerprint(b["output"]),
            "logits_sha256": a["logits_sha256"],
        }
        for a, b in zip(first, actual, strict=True)
    ]
    assert trace_check.answers(rows, first, actual)["logits"] == 2080 * ev.V
    with pytest.raises(ValueError):
        trace_check.answers(rows[::-1], first, actual)
    actual[14]["output"][-1] = 12345
    with pytest.raises(ValueError):
        trace_check.answers(rows, first, actual)


def test_full_corpus_includes_unscored_final_logits():
    score = ev.read(ev.OUT / "reference.json")["wiki"]
    rows = [
        {
            "block": i,
            "tokens": b["targets"] + 1,
            "input_sha256": "0" * 64,
            "bf16_sha256": ev.fingerprint(b),
        }
        for i, b in enumerate(score["blocks"])
    ]
    assert trace_check.wiki(rows, score)["logits"] == 297193 * ev.V
    rows[-1]["tokens"] -= 1
    with pytest.raises(ValueError):
        trace_check.wiki(rows, score)
