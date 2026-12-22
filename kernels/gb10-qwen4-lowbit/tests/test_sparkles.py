"""Checks for the external single-user driver. No weights or CUDA needed."""

import pytest

import engines
import sparkles_check as audit
import sparkles_run as run


def request():
    return {"ids": [7, 5], "ids_sha256": engines.digest([7, 5]), "n": 4}


def result(suffix="2 90 248044"):
    return run.parse(
        "SPARK_RESULT 2 4 3000000 1 1 0 47 7 1 1 1 0 0 " + suffix, request()
    )


@pytest.mark.parametrize("suffix", ["1 90", "2 90", "2 248044 90", "4 7 5 23 248320"])
def test_parse_rejects_malformed_outputs(suffix):
    with pytest.raises(ValueError):
        result(suffix)


def test_parse_eos_and_grade_clock():
    sample, m = result()
    r = request()
    assert sample == {
        "ids_sha256": r["ids_sha256"],
        "total_ms": 3.0,
        "output": [90, 248044],
    }
    audit.meter(m, "df", r, 4)
    grade = {
        **sample,
        "output_sha256": engines.digest(sample["output"]),
        "eos": True,
        "length": 2,
    }
    audit.compare_timing(m, grade)
    with pytest.raises(ValueError):
        audit.compare_timing(m, dict(grade, total_ms=2.999))
    for bad_mode in ("base", "mtp"):
        with pytest.raises(ValueError):
            audit.meter(m, bad_mode, r, 4)


@pytest.mark.parametrize(
    "bad",
    [
        {"prompt_tokens": 4096},
        {"ids_sha256": "f" * 64},
        {"eos": False},
        {"accepted": 8},
        {"output_tokens": 0},
        {"total_ns": 1_000_000},
        {"decode_ms": float("nan")},
        {"decode_ms": 0},
        {"cycles": -1},
        {"peak_gb": -2},
    ],
)
def test_clocks_fail_closed(bad):
    _, m = result()
    with pytest.raises(ValueError):
        audit.meter({**m, **bad}, "df", request(), 4)


def test_public_rate_uses_length_and_summed_time():
    _, a = result()
    _, b = result("4 1 2 3 4")
    b.update(total_ns=7_000_000, decode_ms=4)
    row = audit.public_row("sparkles-df", "all", [a, b], [a, b])
    assert row["wall_tok_s"] == pytest.approx(600)
    assert row["engine_decode_tok_s"] == pytest.approx(800)
    assert row["at_limit"] == 0 and row["matching_bf16"] == 2
    assert row["accepted"] == 2 and row["drafted"] == 14


def test_unchanged_controls():
    ref, stock = audit.controls(audit.ev.OUT.parent)
    assert len(ref["results"]) == 450 and len(stock) == 24
