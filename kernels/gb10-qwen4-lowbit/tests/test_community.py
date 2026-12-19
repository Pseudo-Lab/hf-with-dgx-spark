"""Protect the paired comparison without importing a GPU inference runtime."""

import io
import json
import sys
from copy import deepcopy
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import community_summary as report
import evidence as ev
import footprint
import public_suite as suite


def controls():
    return {name: {"output": [1] * 128} for name in ev.CASES}


def samples():
    result = {}
    for name, (n, sha) in ev.CASES.items():
        sample = {
            "total_ms": 3000,
            "prompt_ms": 85,
            "decode_tok_s": 50,
            "output": [1] * 128,
            "timings": {
                "cache_n": 0,
                "prompt_n": n,
                "prompt_ms": 85,
                "predicted_n": 128,
                "predicted_ms": 2540,
            },
        }
        result[name] = {
            "tokenizer_roundtrip": True,
            "prompt_tokens": n,
            "ids_sha256": sha,
            "samples": [deepcopy(sample) for _ in range(3)],
        }
    return result


def test_comparison_keeps_unstable_outputs_visible():
    data = samples()
    data["code"]["samples"][2]["output"][8] = 12
    rows = report.fixed(data, controls(), server=True)
    assert not rows["code"]["stable"]
    assert rows["code"]["original_common_prefix"] == [128, 128, 8]
    assert rows["short"]["stable"]
    assert rows["short"]["decode_tok_s"]["median"] == 50
    assert rows["short"]["e2e_tok_s"] == 128 / 3


@pytest.mark.parametrize(
    "key,bad",
    [
        ("cache_n", 1),
        ("prompt_n", 50),
        ("predicted_n", 127),
        ("predicted_ms", 2560),
        ("draft_n_accepted", 1),
    ],
)
def test_server_timing_constraints(key, bad):
    data = samples()
    data["short"]["samples"][0]["timings"][key] = bad
    with pytest.raises(ValueError):
        report.fixed(data, controls(), server=True)


@pytest.mark.parametrize(
    "key,bad",
    [
        ("prompt_tokens", 846),
        ("ids_sha256", "0" * 64),
        ("tokenizer_roundtrip", False),
        ("samples", []),
    ],
)
def test_identical_token_inputs(key, bad):
    data = samples()
    data["code"][key] = bad
    with pytest.raises(ValueError):
        report.fixed(data, controls(), server=True)


def test_payload_denominator():
    base = ev.read(ev.OUT / "reference.json")
    assert footprint.aligned(base["model_bytes"]) == {
        "text_bytes": 2 * footprint.TEXT,
        "text_bpw": 16,
    }
    weights = ev.read(ev.OUT / "compact-fast.json")
    assert footprint.aligned(weights["model_bytes"])["text_bpw"] == pytest.approx(
        3.48565, abs=1e-5
    )


def test_public_rejects_new_sources(tmp_path):
    p = tmp_path / "prompts.txt"
    p.write_text("PROMPTS = [('x','y')] * 12")
    with pytest.raises(ValueError, match="changed"):
        suite.prompts(p)


def event(**kwargs):
    return b"data: " + json.dumps(kwargs).encode() + b"\n\n"


def test_read_streamed_reasoning_and_report_usage(monkeypatch):
    ticks = iter((0, 10**8, 11 * 10**8, 12 * 10**8))
    monkeypatch.setattr(suite.time, "perf_counter_ns", lambda: next(ticks))

    def call(url, body):
        assert url == "/v1/chat/completions"
        assert body["cache_prompt"] is False
        return io.BytesIO(
            event(choices=[{"delta": {"reasoning_content": "early"}}])
            + event(choices=[{"delta": {"content": "last"}, "finish_reason": "stop"}])
            + event(
                usage={"prompt_tokens": 24, "completion_tokens": 37},
                timings={"cache_n": 0},
            )
            + b"data: [DONE]\n\n"
        )

    result = suite.request(call, "model", "example", 512)
    assert result["ttft_ms"] == 100
    assert result["decode_tok_s"] == 36
    assert result["total_ms"] == 1200


def test_stream_is_not_complete_without_usage():
    with pytest.raises(RuntimeError, match="Incomplete"):
        suite.request(lambda *args: io.BytesIO(b"data: [DONE]\n\n"), "m", "p", 128)


def test_draft_effect_compares_ids_even_when_answers_match():
    trial = {
        "cases": samples(),
        "quality": {
            "checks": [{"output": [32, 24], "correct": True}],
            "answers": [{"output": [2], "correct": False}],
        },
    }
    changed = deepcopy(trial)
    changed["quality"]["checks"][0]["output"] = [11]
    changed["cases"]["short"]["samples"][1]["output"][7] = 4
    stats = report.draft_effect(trial, changed)
    assert stats["checks"]["correct"] == 1
    assert stats["checks"]["identical"] == 0
    assert stats["answers"]["identical"] == 1
    assert stats["short"] == {"identical": 2, "prefixes": [128, 7, 128]}


def test_pair_public_prompt_tags_before_speed_comparison():
    baseline = {
        "samples": [
            {
                "tag": str(i),
                "ids_sha256": "0" * 64,
                "prompt_tokens": 42,
                "output_tokens": 512,
                "decode_tok_s": 53,
                "total_ms": 10500,
            }
            for i in range(24)
        ]
    }
    second = deepcopy(baseline)
    for sample in second["samples"][12:]:
        sample["decode_tok_s"] *= 4
    output = report.public_pairs(baseline, second)
    assert output["decode_tok_s"]["median"] == 2
    assert output["decode_tok_s"]["wins"] == 12
    assert output["e2e_tok_s"]["wins"] == 0
    assert output["both_at_limit"] == 24
    second["samples"][0]["ids_sha256"] = "1" * 64
    assert report.public_pairs(baseline, second) == {"matched": False}


def test_compatible_text_payload_and_time_window():
    result = {}
    report.local_rows(ev.OUT, ev.read(ev.OUT / "reference.json"), result)
    local = result["krew-compact-fast"]
    assert local["cases"]["short"]["decode_tok_s"]["median"] == pytest.approx(
        55.4470, abs=0.0001
    )
    assert local["quality"]["natural"]["correct"] == 130
    assert local["text_bytes"] == 24_189_576_992
    assert result["krew-lossless-plus"]["wiki"]["agreement"] == 1


def test_gguf_size_and_importance_records():
    sizes = ev.read(report.OUT / "footprint.json")
    assert report.totals(sizes)["Q2_K"]["text_bpw"] == pytest.approx(4.01364, abs=1e-5)
    sizes["Q2_K"]["importance_metadata"].clear()
    with pytest.raises(ValueError, match="importance metadata"):
        report.totals(sizes)


def test_clock_domains():
    row = {
        "output_tokens": 512,
        "total_ms": 10299.0,
        "ttft_ms": 80.0,
        "decode_tok_s": 50,
    }
    with pytest.raises(ValueError):
        report.quick_suite.check_time(row)
    before = row.copy()
    report.quick_suite.check_time(row, vllm=True)
    assert row == before
    for bad in (
        {"total_ms": 10297.9},
        {"ttft_ms": -1},
        {"decode_tok_s": float("inf")},
        {"total_ms": 10219.9, "ttft_ms": 0.1},
        {"decode_tok_s": 0},
    ):
        with pytest.raises(ValueError):
            report.quick_suite.check_time(row | bad, vllm=True)


def test_draft_ids_and_clocks():
    folder = report.OUT
    if not (folder / "vllm-7.json").is_file():
        pytest.skip("Optional vLLM logs")
    base, spec = [ev.read(folder / f"vllm-{i}.json") for i in (0, 7)]
    report.validate_mode(base, "vllm-0", False)
    self_pair = report.draft_effect(base, base)
    assert self_pair["public"] == {"identical": 24, "requests": 24}
    result = report.draft_effect(base, spec)
    assert 0 <= result["public"]["identical"] <= 24
    assert report.vllm_timing(base)["max_excess_ms"] <= 2.0
    sample = spec["public"]["samples"][0]
    sample.pop("output_sha256")
    with pytest.raises(ValueError, match="Partial"):
        report.draft_effect(base, spec)
    sample["tag"] = "wrong"
    with pytest.raises(ValueError, match="inputs"):
        report.draft_effect(base, spec)
