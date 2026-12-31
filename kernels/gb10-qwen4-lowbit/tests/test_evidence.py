"""CPU-only negative controls for the published measurements."""

import sys
from copy import deepcopy
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import evidence as ev
import grading
import holdout
import summarize


@pytest.fixture(scope="module")
def baseline():
    return ev.read(ev.OUT / "reference.json")


def test_historical_staging_helper(tmp_path, monkeypatch, baseline):
    path = summarize.RMS / "benchmark_model.py"
    old = baseline["sources"][path.name]
    assert summarize.harness_matches(path, old)
    assert summarize.harness_matches(path, summarize.STAGING_FIX)
    assert not summarize.harness_matches(path, "0" * 64)
    copy = tmp_path / path.name
    copy.write_bytes(path.read_bytes())
    assert not summarize.harness_matches(copy, old)
    monkeypatch.setattr(summarize, "RMS", tmp_path)
    copy.write_bytes(copy.read_bytes() + b"# unrelated edit\n")
    assert not summarize.harness_matches(copy, old)
    altered = deepcopy(baseline)
    altered["sources"][path.name] = summarize.STAGING_FIX
    with pytest.raises(ValueError, match="Reference staging helper"):
        summarize.sources(altered, False)


def test_historical_cache_reader(tmp_path, monkeypatch, baseline):
    path = ev.HERE / "record.py"
    old = baseline["sources"][path.name]
    assert old == summarize.FIRST_RECORD
    assert summarize.digest(path.read_bytes()) == summarize.NAMED_RECORD
    assert summarize.harness_matches(path, old)
    assert not summarize.harness_matches(path, summarize.STRIPED_RECORD)
    assert not summarize.harness_matches(path, "0" * 64)
    copy = tmp_path / path.name
    copy.write_bytes(path.read_bytes())
    assert not summarize.harness_matches(copy, old)
    for newer in (summarize.STRIPED_RECORD, summarize.NAMED_RECORD):
        altered = deepcopy(baseline)
        altered["sources"][path.name] = newer
        with pytest.raises(ValueError, match="Reference cache reader"):
            summarize.sources(altered, False)
    monkeypatch.setattr(ev, "HERE", tmp_path)
    assert summarize.harness_matches(copy, old)
    copy.write_bytes(copy.read_bytes() + b"# unrelated edit\n")
    assert not summarize.harness_matches(copy, old)


def test_integrity():
    data = summarize.collect(ev.OUT)
    assert set(ev.EXACT).issubset(data)
    summarize.export(ev.OUT, data, False)
    for key in ev.EXACT:
        assert data[key]["logits"] == 238883840
        assert data[key]["cache_values"] == 45736000
        assert data[key]["wiki"]["targets"] == 297047
        assert data[key]["wiki"]["agreement"] == 1.0
        assert data[key]["wiki"]["mean_kl"] == 0
        assert data[key]["quality"]["choice"]["correct"] == 164


@pytest.mark.parametrize("item", ("traces", "quality", "wiki"))
def test_independent_reference_required(baseline, item):
    x = ev.read(ev.OUT / "compact-fast.json")
    x["verified"][item] = "f" * 64
    with pytest.raises(ValueError, match="Independent"):
        ev.validate(x, baseline)


@pytest.mark.parametrize(
    "kind",
    (
        "score",
        "buffer",
        "cache",
        "weight",
        "prompt",
        "timing",
        "source",
        "memory",
        "wiki",
    ),
)
def test_reject_mutated_records(baseline, kind):
    x = ev.read(ev.OUT / "lossless-plus.json")
    if kind == "score":
        x["traces"]["short"]["raw_sha256"] = "0" * 64
        x["verified"]["traces"] = ev.fingerprint(x["traces"])
    elif kind == "buffer":
        x["weights"]["checked"]["unchanged_and_buffers"] -= 35
    elif kind == "cache":
        x["traces"]["code"]["cache"]["tail"]["elements"] -= 1
    elif kind == "weight":
        x["weights"]["different_elements"] += 1
    elif kind == "prompt":
        x["timing"]["cases"]["short"]["ids_sha256"] = "f" * 64
    elif kind == "timing":
        x["timing"]["cases"]["code"]["samples"].pop()
    elif kind == "source":
        x["build"]["gb10-qwen4-lowbit"]["kernel"]["dirty"] = True
    elif kind == "wiki":
        x["wiki"]["blocks"][20]["agree"] -= 1
        x["verified"]["wiki"] = ev.fingerprint(x["wiki"])
    elif kind == "memory":
        x["timing"]["peak"] = x["timing"]["reserved"] + 1
    with pytest.raises(ValueError):
        ev.validate(x, baseline)


def test_bit_overhead_and_reconstruction(baseline):
    x = ev.read(ev.OUT / "compact-fast.json")
    x["storage"]["model_bpw"] -= 0.01
    with pytest.raises(ValueError, match="bits per weight"):
        ev.validate(x, baseline)
    x["reference"] = "original"
    with pytest.raises(ValueError, match="Reference type"):
        ev.validate(x, baseline)


def test_changed_wiki_and_holdout(baseline):
    w = deepcopy(baseline["wiki"])
    w["blocks"][0]["kl_positions"] -= 1
    with pytest.raises(ValueError):
        ev.distribution(w, exact=True)
    d = deepcopy(baseline["quality"])
    d["kmmlu"][0]["choice_correct"] = False
    with pytest.raises(ValueError):
        ev.quality(d, baseline["quality"])
    d = deepcopy(baseline["quality"])
    d["checks"][0]["ids_sha256"] = "0" * 64
    with pytest.raises(ValueError):
        ev.quality(d, baseline["quality"])


def test_paired_flip_probability():
    a = [{"correct": True}] * 6
    b = [{"correct": False}] * 6
    assert ev.transitions(a, b)["mcnemar_p"] == 1 / 32
    assert ev.transitions(a, a)["mcnemar_p"] == 1
    assert ev.transitions(b, a)["wrong_to_correct"] == 6


@pytest.mark.parametrize(
    ("s", "label"),
    [
        ("정답은 **B**입니다.", "B"),
        ("\n### 정답: (A)\n추가 설명", "A"),
        ("정답 D번", "D"),
        ("C. 지금부터", "C"),
        ("**Answer is D**", "D"),
        ("BASIC", "other"),
        ("A가 아닌 D", "other"),
        ("정답\nA", "other"),
        ("모두 오답이다. A", "other"),
        ("", "other"),
    ],
)
def test_leading(s, label):
    assert grading.leading(s) == label


@pytest.mark.parametrize(
    ("s", "eos", "correct", "relaxed"),
    [
        ("10 - 3 = 7\n#### 7", True, True, True),
        ("#### 7\n정답", True, False, True),
        ("#### 7", False, False, False),
        ("7.0", True, False, True),
        ("7\n#### 5", True, False, False),
        ("7\n#### 7원", True, False, True),
        ("#### 7.7", True, False, False),
        ("#### 0,7", True, False, False),
    ],
)
def test_arithmetic(s, eos, correct, relaxed):
    result = holdout.arithmetic(s, 7, eos)
    assert result["correct"] is correct
    assert result["last_number"] is relaxed
