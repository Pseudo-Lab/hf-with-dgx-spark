"""CPU tests for the independent greedy, long-context and output-layer audits."""

import copy
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import evidence as ev
import greedy_check as greedy
import head_check as head
import long_check as duration


def test_rust_deployments():
    for prefix, screened, resident in (
        ("", False, False),
        ("screen-", True, False),
        ("resident-", True, True),
    ):
        method = prefix + "rust-mtauto"
        assert greedy.settings(method) == ("mtauto", screened, resident)
        assert greedy.rust(method)
        assert not greedy.rust(prefix + "mtauto")
    for bad in (
        "resident-rust-plain",
        "rust-dfauto",
        "mtauto-rust",
        "screen-screen-rust-mtauto",
    ):
        with pytest.raises(ValueError):
            greedy.settings(bad)


def test_greedy_coverage():
    covered = {
        "matched": [1, 1, 2],
        "single_steps": 1,
        "checked": [[2, 0, 1], [2, 1, 1], [2, 2, 2]],
        "output_tokens": 11,
        "projected": 13,
    }
    assert greedy.coverage([covered], 2, True)["accepted"] == 5
    greedy.coverage([dict(covered, projected=0)], 2, False)
    for projected in (0, 9, 10, 12, 14):
        with pytest.raises(ValueError, match="Skipped"):
            greedy.coverage([dict(covered, projected=projected)], 2, True)
    mixed = {
        "matched": [0, 1, 0, 0, 1, 0, 0, 0],
        "checked": [[1, 1, 1], [7, 4, 1]],
        "output_tokens": 8,
        "projected": 10,
        "single_steps": 0,
    }
    assert greedy.coverage([mixed], 7, True)["blocks"] == 2
    with pytest.raises(ValueError):
        greedy.coverage([dict(mixed, projected=9)], 7, True)
    greedy.coverage(
        [{"matched": [0], "output_tokens": 1, "single_steps": 0, "projected": 0}],
        0,
        True,
    )


def test_small_output_and_stop():
    trace = {"short": {"output": [4, 5], "cache": "cache"}}
    row = {
        "prompt_sha256": "a",
        "output_sha256": "b",
        "state": {"c": 1},
        "scores_sha256": ["d"],
    }
    ctrl = {
        "traces": trace,
        "weights": {},
        "quality": {"checks": [{"output": [4, 248046]}]},
    }
    old = {"verified": "prior", "forced": {}, "cases": [row]}
    answers = {"answers": [{"output": [13, 248044]}]}
    f = ev.fingerprint
    sample = {"output_tokens": 2, "output_sha256": f([4, 5])}
    d = {
        "baseline": "prior",
        "traces_sha256": f(trace),
        "greedy_traces": {"short": f([[4, 5], "cache"])},
        "weights_sha256": f({}),
        "forced_sha256": f({}),
        "rejected": 13,
        "natural": {"kmmlu": [f([13, 248044])], "json": [f([4, 248046])]},
        "limits": [greedy.boundary_record(row)],
        "timing": {"cases": {"short": {"samples": [sample]}}},
    }
    greedy.identity(d, ctrl, answers, old)
    for key in ("output", "input", "state", "full"):
        clone = copy.deepcopy(d)
        clone["limits"][0][key] = "changed"
        with pytest.raises(ValueError):
            greedy.identity(clone, ctrl, answers, old)
    for key in ("kmmlu", "json"):
        clone = copy.deepcopy(d)
        clone["natural"][key][0] = f([4])
        with pytest.raises(ValueError):
            greedy.identity(clone, ctrl, answers, old)
    sample["output_sha256"] = f([4])
    with pytest.raises(ValueError):
        greedy.identity(d, ctrl, answers, old)


def test_long_bounds_and_clock():
    for cap in duration.LIMITS:
        records = [c for c in duration.CASES if c[0] == cap]
        assert records[0] == records[-1]
        assert all(size + n - 1 <= cap for _, _, size, n in records)
        assert len([size for _, _, size, n in records if size + n - 1 == cap]) == 1
    sample = {
        "output_tokens": 128,
        "output_sha256": "abcd",
        "ttft_ms": 250,
        "total_ms": 1520,
        "decode_tok_s": 100,
    }
    duration.sample(sample, 128, "abcd")
    for key, value in (
        ("output_tokens", 127),
        ("output_sha256", "abce"),
        ("total_ms", 1519),
        ("ttft_ms", 0),
        ("decode_tok_s", float("inf")),
    ):
        with pytest.raises(ValueError):
            duration.sample(dict(sample, **{key: value}), 128, "abcd")


def index_example():
    base = {
        k: None
        for k in (
            "model",
            "seed",
            "sm",
            "driver",
            "cuda",
            "torch",
            "torch_git",
            "transformers",
            "nvidia-cublas",
            "kernels",
            "triton",
            "python",
            "pyarrow",
        )
    }
    base.update(
        revision=ev.REVISION,
        gpu="NVIDIA GB10",
        traces={k: {"raw_sha256": k} for k in ("short", "code")},
    )
    d = copy.deepcopy(base)
    example = {
        "tied_positions": 1,
        "kept": [256] * 256,
        "peer_overflows": 0,
        "logits_checked": 256 * ev.V,
        "argmax_checks": 512,
        "differences": {"batched": {"id": 1, "bf16_value": 0}},
    }
    d.update(
        native_sha256=ev.fingerprint(base["traces"]),
        native_logits=["short", "code"],
        sources=dict.fromkeys(head.SOURCES, "7" * 64),
        build={
            k: {"commit": "9" * 40, "dirty": False}
            for k in ("kernel", "kernel-builder")
        },
        index_bytes=greedy.INDEX_BYTES,
        index_ms=100.0,
        peer=None,
        samples={
            "native": {"inputs": "1" * 64, "scores": "2" * 64},
            "rounding": {"inputs": "3" * 64, "scores": "4" * 64},
        },
        records=[
            {
                "width": d,
                "native": copy.deepcopy(example),
                "rounding": copy.deepcopy(example),
                "us": {
                    k: [3.0] * head.ROUNDS
                    for k in ("batched", "lossless", "serial", "screen")
                },
            }
            for d in head.WIDTHS
        ],
    )
    d["verified"] = ev.fingerprint(d)
    return d, base


def test_unrelated_or_missing_head_inputs():
    d, base = index_example()
    assert len(head.validate(d, base, git=False)) == 8
    for key, val in [
        ("tied_positions", 0),
        ("kept", [2] * 256),
        ("logits_checked", ev.V),
        ("argmax_checks", 256),
        ("peer_overflows", 1),
    ]:
        item = copy.deepcopy(d)
        item["records"][-1]["rounding"][key] = val
        del item["verified"]
        item["verified"] = ev.fingerprint(item)
        with pytest.raises(ValueError):
            head.validate(item, base, git=False)
    d["records"][0]["us"]["screen"].pop()
    with pytest.raises(ValueError, match="Changed record"):
        head.validate(d, base, git=False)
