"""Audit Rust results with synthetic, CPU-only rows, even after re-hashing edits."""

import sys
from collections import Counter
from copy import deepcopy
from math import comb
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import evidence as ev
import head_check
import qsa_check as q
import retrieval_check as retrieval
import rust_check
import search_check as s

SHA = "5" * 64
ENV = dict.fromkeys(
    (
        "sm",
        "driver",
        "cuda",
        "torch",
        "torch_git",
        "transformers",
        "nvidia-cublas",
        "kernels",
        "triton",
        "seed",
        "python",
        "pyarrow",
        "model",
    ),
    "test",
)
ENV.update(gpu="NVIDIA GB10", revision=ev.REVISION)
BUILD = {k: {"dirty": False, "commit": "3" * 40} for k in ("kernel", "kernel-builder")}


def signed(record):
    record.pop("verified", None)
    record["verified"] = ev.fingerprint(record)
    return record


def test_cancellation_and_schedule():
    assert q.expectation() == {
        "queries": 3 * comb(128, 3),
        "columns": [0, 256, 512],
        "sha256": "83d6f9a116d2fa3f25d8395115f1cf513fe95d00587cc2908f1d6e0a3341526c",
    }
    for col in zip(*(q.order(i) for i in range(q.ROUNDS)), strict=True):
        assert Counter(col) == dict.fromkeys(q.METHODS, 2)
    assert q.counts(2049) == {
        "score_count": 512,
        "index_bytes": 2049 * 2051 * 4,
        "packed_bytes": 2049 * 17 * 4,
    }
    assert q.counts(32768)["packed_bytes"] == 32 * 1024**2
    assert s.ORDER == "ABBABAAB"


def selector():
    results = {
        **ENV,
        "sources": dict.fromkeys(q.SOURCES, SHA),
        "build": deepcopy(BUILD),
        "tree": q.expectation(),
        "prefill": [],
        "decode": [],
    }
    for n in q.LENGTHS:
        results["prefill"].append(
            {
                "n": n,
                "masks": [SHA] * ((n + 1023) // 1024),
                "indices": SHA,
                "inputs": [SHA, SHA],
                "packed": SHA,
                "times": {
                    phase: {
                        method: {"ms": [1.0] * q.ROUNDS, "peak_bytes": n * 10000}
                        for method in q.METHODS
                    }
                    for phase in q.PHASES
                },
                **q.counts(n),
            }
        )
    for cap in q.CAPACITIES:
        for d in q.WIDTHS:
            results["decode"].append(
                {
                    "capacity": cap,
                    "width": d,
                    "us": {k: [1.0] * head_check.ROUNDS for k in ("rust", "triton")},
                    "output": [SHA] * len(head_check.STARTS),
                }
            )
    return results


@pytest.mark.parametrize(
    "change", ("tree", "bytes", "prefix", "timing", "decode", "peak", "missing")
)
def test_selector_provenance(change):
    data = selector()
    q.validate(signed(data), ENV, git=False)
    last = data["prefill"][-1]
    if change == "tree":
        data["tree"]["sha256"] = SHA
    elif change == "bytes":
        last["packed_bytes"] += 1
    elif change == "prefix":
        last["masks"].pop()
    elif change == "timing":
        last["times"]["select"]["triangle"]["ms"][0] = 0.0
    elif change == "decode":
        data["decode"][0]["us"]["rust"].pop()
    elif change == "peak":
        last["times"]["with_masks"]["membership"]["peak_bytes"] = 0
    elif change == "missing":
        data["prefill"].pop(2)
    with pytest.raises(ValueError):
        q.validate(signed(data), ENV, git=False)


def queries(rate):
    rows = []
    for rep in (1, 2):
        for i in range(12):
            rows.append(
                {
                    "tag": f"c1r{rep}n{i}",
                    "kind": "math",
                    "prompt_tokens": 37,
                    "input_sha256": SHA,
                    "ids_sha256": SHA,
                    "output_sha256": SHA,
                    "stop": "stop",
                    "ttft_ms": 100.0,
                    "output_tokens": 4,
                    "decode_tok_s": rate,
                    "total_ms": 100.0 + 3000 / rate,
                    "matched": [0, 0, 1, 0, 0, 0],
                    "single_steps": 0,
                    "checked": [[2, 2, 1]],
                    "drafted": [[2, 3, 1]],
                }
            )
    return {
        "source": s.community.suite.SOURCE,
        "sha256": s.community.suite.BENCH_SHA,
        "samples": rows,
    }


def matched():
    target = {"model_bytes": 42, "weights": {"w": SHA}, "traces": {"a": SHA}}
    stock = {"verified": SHA, "public": queries(6.0)}
    data = {
        **ENV,
        "sources": dict.fromkeys(s.SOURCES, SHA),
        "build": {p.name: deepcopy(BUILD) for p in s.BUILDS},
        "profile": s.greedy_check.PROFILE,
        "control": SHA,
        "weights": ev.fingerprint(target["weights"]),
        "model_bytes": 42,
        "load_peak": 47,
        "load_s": 11.5,
        "prepare_s": 1.0,
        "runs": [],
    }
    for i, letter in enumerate(s.ORDER):
        telemetry = {
            "temperature_c": "41",
            "sm_mhz": "2300",
            "mem_mhz": "3890",
            "power_w": "52.5",
        }
        data["runs"].append(
            {
                "run": i,
                "search": letter,
                "public": queries(10.0 if letter == "A" else 12.0),
                "traces_sha256": ev.fingerprint(target["traces"]),
                "index_bytes": s.greedy_check.INDEX_BYTES,
                "prefill_bytes": 0,
                "draft_bytes": 1717249536 + (71516160 if letter == "B" else 131112960),
                "draft_s": 1.0,
                "capture_s": 2.0,
                "before": telemetry,
                "after": telemetry.copy(),
            }
        )
    return data, target, stock


def test_totals_and_pairing():
    data, target, stock = matched()
    result = s.validate(signed(data), ENV, target, stock, git=False)
    assert result["wins_requests"] == 96 and result["wins_sets"] == 4
    assert result["decode_ratio"] == pytest.approx(1.2)
    assert result["e2e_ratio"] == pytest.approx(400 / 350)
    assert result["aggregate"]["B"]["decode_tokens"] == 288
    assert [p["a_run"] for p in result["comparisons"]] == [0, 3, 5, 6]
    assert [p["b_run"] for p in result["comparisons"]] == [1, 2, 4, 7]
    assert result["runs"][4]["proposals"] == 72
    assert result["runs"][4]["verified_proposals"] == 48
    assert len(s.table(result["runs"]).splitlines()) == 9
    first, second = queries(10.0)["samples"][:2]
    second.update(decode_tok_s=30.0, total_ms=200.0)
    assert s.aggregate([first, second])["decode_tok_s"] == pytest.approx(15.0)


@pytest.mark.parametrize(
    "change",
    (
        "tokens",
        "id",
        "draft",
        "order",
        "shape",
        "dirty",
        "warm",
        "incomplete",
        "provenance",
        "depth",
    ),
)
def test_matched_rejects(change):
    data, target, stock = matched()
    run = data["runs"][3]
    sample = run["public"]["samples"][5]
    if change == "tokens":
        sample["output_sha256"] = "0" * 64
    elif change == "id":
        sample["ids_sha256"] = "0" * 64
    elif change == "draft":
        run["draft_bytes"] += 1
    elif change == "order":
        run["search"] = "B"
    elif change == "shape":
        run["index_bytes"] = 0
    elif change == "dirty":
        data["build"][retrieval.RUST.name]["kernel"]["dirty"] = True
    elif change == "warm":
        sample["cache_n"] = 12
    elif change == "incomplete":
        data["runs"].pop()
    elif change == "provenance":
        data["sources"].pop("search_run.py")
    elif change == "depth":
        sample["drafted"] = [[2, 5, 1]]
    with pytest.raises(ValueError):
        s.validate(signed(data), ENV, target, stock, git=False)


def projection():
    ref = {**ENV, "traces": {k: {"raw_sha256": SHA} for k in ("short", "code")}}
    data = {
        **ENV,
        "inputs": SHA,
        "logits": [SHA, SHA],
        "sources": dict.fromkeys(retrieval.SOURCES, SHA),
        "build": {p.name: deepcopy(BUILD) for p in retrieval.BUILDS},
        "sizes": {
            "bf16": ev.V * 4096,
            "w2": ev.V * 528,
            "w1g128": ev.V * 320,
            "w1g256": ev.V * 288,
        },
        "oracles": {"w1g256": SHA, "w1g128": SHA},
        "samples": [],
    }
    for d in retrieval.WIDTHS:
        data["samples"].append(
            {
                "width": d,
                "scores": {
                    key: {
                        "sha256": SHA,
                        "quality": {
                            "same_first": 256,
                            **dict.fromkeys(map(str, retrieval.SIZE), 256),
                        },
                    }
                    for key in retrieval.METHODS
                },
                "us": {key: [1.0] * head_check.ROUNDS for key in retrieval.METHODS},
            }
        )
    return data, ref


@pytest.mark.parametrize(
    "change", ("oracle", "shortlist", "bytes", "reference", "time", "width")
)
def test_projection(change):
    data, ref = projection()
    rows = retrieval.validate(signed(data), ref, git=False)
    assert len(retrieval.table(rows).splitlines()) == 29
    if change == "oracle":
        data["oracles"]["w1g128"] = "0" * 64
    elif change == "shortlist":
        rows[2]["scores"]["w1g256"]["quality"]["128"] = 257
    elif change == "bytes":
        data["sizes"]["w2"] = 52
    elif change == "reference":
        rows[0]["scores"]["bf16"]["quality"]["same_first"] = 255
    elif change == "time":
        rows[3]["us"]["w2"][1] = True
    elif change == "width":
        rows.pop()
    with pytest.raises(ValueError):
        retrieval.validate(signed(data), ref, git=False)


def mock_panel():
    labels = []
    full = []
    timed = []
    for i in range(450):
        task = "kmmlu" if i < 250 else ("ko" if i < 350 else "en")
        row = {
            "task": task,
            "row": i,
            "correct": bool(i % 3),
            "ids_sha256": SHA,
            "output_sha256": SHA,
            "logits_sha256": SHA,
            "eos": True,
            "length": 4,
        }
        labels.append(row)
        sample = {
            "ids_sha256": SHA,
            "output_sha256": SHA,
            "eos": True,
            "output_tokens": 4,
            "matched": [0, 0, 1, 0, 0, 0],
            "single_steps": 0,
            "checked": [[2, 2, 1]],
            "drafted": [[2, 3, 1]],
        }
        full.append(
            dict(
                **sample, projected=0, logits_sha256=SHA, row_digest=ev.fingerprint(row)
            )
        )
        timed.append(
            dict(
                **sample,
                projected=3,
                first_ns=100000000,
                last_ns=130000000,
                total_ns=132000000,
            )
        )
    return {"full": full, "timed": timed}, labels


def test_bilingual_metrics():
    data, labels = mock_panel()
    summary = rust_check.detail(data, labels)
    assert summary["positions"] == 450 * 4
    assert summary["logits"] == 450 * 4 * 248320
    assert summary["proposals"]["proposals"] == 1350
    rates = summary["rates"]
    assert rates["all"]["decode_tok_s"] == pytest.approx(100.0)
    assert rates["ko"]["questions"] == 100 and rates["en"]["questions"] == 100
    assert rates["kmmlu"]["correct"] == 166
    assert rates["en"]["wall_seconds"] == pytest.approx(13.2)


@pytest.mark.parametrize(
    "edit",
    ("pending", "timing", "repeats", "logits", "grade", "order", "shortcut", "tail"),
)
def test_holdout_must_agree(edit):
    data, labels = mock_panel()
    a, b = data["full"][11], data["timed"][11]
    if edit == "pending":
        data["timed"].pop()
    elif edit == "timing":
        b["last_ns"] = b["total_ns"] + 1
    elif edit == "repeats":
        b["drafted"] = [[2, 2, 1]]
    elif edit == "logits":
        a["logits_sha256"] = "7" * 64
    elif edit == "grade":
        labels[11]["correct"] = not labels[11]["correct"]
    elif edit == "order":
        data["full"].reverse()
    elif edit == "shortcut":
        a["projected"] = 3
    elif edit == "tail":
        b["eos"] = False
    with pytest.raises(ValueError):
        rust_check.detail(data, labels)
