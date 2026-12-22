"""Paired controls for exact wide expert grouping."""

import copy

import pytest

import many_check as check


def test_inputs_use_distinct_questions_and_no_math_translations():
    _, _, answers = check.controls(check.ev.OUT, check.final_summary.DEST, False)
    original = answers["results"]
    ordered = [original[i] for i in check.selected()]
    assert len({x["ids_sha256"] for x in ordered}) == 64
    assert len({x["row"] for x in ordered if x["task"] != "kmmlu"}) == 32
    assert [x["task"] for x in ordered] == ["kmmlu", "ko", "kmmlu", "en"] * 16
    groups = check.natural_groups()
    assert list(map(len, groups)) == [64, 64, 64, 58, 64, 64, 64, 8]
    assert [j for g in groups for j in g] == list(range(450))
    for g in groups:
        assert len({check.holdout.LIMITS[original[j]["task"]] for j in g}) == 1


@pytest.mark.parametrize("step", range(8))
def test_each_order_checks_the_same_work_and_width(step):
    tag = "ABCDDCBA"[step]
    width = {"A": 16, "B": 32, "C": 64, "D": 64}[tag]
    indices = check.groups(step)
    assert len(indices) == 64 // width and all(len(g) == width for g in indices)
    expected = list(range(64))
    if step >= 4:
        expected.reverse()
    assert [j for g in indices for j in g] == expected
    fixed = [{"output_sha256": str(i), "state": i} for i in range(64)]
    timed = [
        {
            "requests": part,
            "count": 64,
            "ttft_ms": 1,
            "decode_ms": 20,
            "total_ms": 22,
            "output_sha256": [str(i) for i in part],
        }
        for part in indices
    ]
    run = {
        "step": step,
        "width": width,
        "method": tag,
        "combined": tag != "D",
        "expert_width": 16 if tag == "D" else width,
        "guard_count": 6,
        "peak_bytes": 2,
        "timed": timed,
        "setup_s": 1.25,
        "screened": 4032,
        "full": check.ev.fingerprint([fixed[i] for i in expected]),
    }
    check.check_run(run, step, fixed, 1)
    for changes in [
        {"step": step + 1},
        {"method": "E"},
        {"combined": tag == "D"},
        {"expert_width": 8},
        {"peak_bytes": 1},
        {"timed": []},
        {"screened": 4096},
        {"guard_count": 5},
        {"full": "bad"},
        {"width": float(width)},
        {"setup_s": float("nan")},
    ]:
        with pytest.raises(ValueError):
            check.check_run({**run, **changes}, step, fixed, 1)
    for key, value in [
        ("requests", []),
        ("output_sha256", []),
        ("count", 63),
        ("decode_ms", 22),
        ("ttft_ms", 0),
    ]:
        bad = copy.deepcopy(run)
        bad["timed"][0][key] = value
        with pytest.raises(ValueError):
            check.check_run(bad, step, fixed, 1)
    fixed[20]["state"] += 1
    with pytest.raises(ValueError):
        check.check_run(run, step, fixed, 1)


def test_do_not_count_finished_slots_as_tokens():
    indices = [0, 1, 2]
    labels = [
        {
            "length": length,
            "task": "kmmlu",
            "output_sha256": str(i),
            "eos": True,
            "ids_sha256": str(i + 10),
            "logits_sha256": str(i + 20),
            "correct": i != 1,
        }
        for i, length in enumerate([1, 2, 6])
    ]
    row = {
        "requests": indices,
        "width": 3,
        "limit": 32,
        "first_ns": 10**9,
        "last_ns": 3 * 10**9,
        "total_ns": 4 * 10**9,
        "lengths": [1, 2, 6],
        "output_sha256": ["0", "1", "2"],
        "full": check.ev.fingerprint(check.natural_case(indices, labels)),
        "screened": 15,
        "peak_bytes": 1,
    }
    check.check_tail(row, indices, labels)
    measured = check.natural_stats([row], indices, labels)
    assert measured["tokens"] == 9 and measured["correct"] == 2
    assert measured["wall_tok_s"] == 2.25
    assert measured["decode_tok_s"] == 3
    assert measured["utilization"] == 6 / 15
    assert measured["seconds_per_correct"] == 2
    for changes in [
        {"requests": [0, 1, False]},
        {"requests": [0, 1, 2.0]},
        {"screened": 6},
        {"limit": 384},
        {"lengths": [1, 2, 5]},
        {"output_sha256": ["1", "0", "2"]},
        {"first_ns": 0},
        {"total_ns": 2 * 10**9},
        {"last_ns": 10**9},
        {"full": "bad"},
    ]:
        with pytest.raises(ValueError):
            check.check_tail(row | changes, indices, labels)
    labels[1]["logits_sha256"] = "changed"
    with pytest.raises(ValueError):
        check.check_tail(row, indices, labels)
