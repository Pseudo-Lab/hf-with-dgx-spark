"""Keep the private external rollout paired to exactly one public comparison."""

import sys
from copy import deepcopy
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import engines
import external_eval as runner
import external_summary as check
import holdout


def input_row(i):
    ids = [30, i]
    return {"ids": ids, "n": 32, "ids_sha256": engines.digest(ids)}


def test_resume_after_interrupt(tmp_path):
    p = tmp_path / "sample.json"
    inputs = [input_row(i) for i in range(450)]
    calls = []

    def step(ids, n):
        assert n == 32
        calls.append(ids[-1])
        if len(calls) == 14:
            raise RuntimeError("Stopped")
        return {"total_ms": 1, "output": [32, 248044]}

    with pytest.raises(RuntimeError, match="Stopped"):
        runner.generate(inputs, p, "demo", {}, step)
    assert len(check.ev.read(p)["samples"]) == 10
    assert p.stat().st_mode & 0o077 == 0
    with pytest.raises(ValueError, match="changed"):
        runner.generate(inputs, p, "other", {}, step)
    runner.generate(inputs, p, "demo", {}, step)
    assert calls[14] == 10 and calls[-1] == 449
    assert len(check.ev.read(p)["samples"]) == 450


@pytest.mark.parametrize(
    "ids", [[], [22], [248044, 3, 248046], [300000, 248044], [1] * 33, [True, 248044]]
)
def test_no_incomplete_id_record(ids):
    row = input_row(1)
    with pytest.raises(ValueError):
        runner.check(row, dict(row, output=ids))


def synthetic():
    rows = []
    for kind, n in [("kmmlu", 250), ("ko", 100), ("en", 100)]:
        for i in range(n):
            row = {
                "subject": kind,
                "row": i,
                "task": kind,
                "ids_sha256": engines.digest([len(rows)]),
                "total_ms": 12.5,
                "length": 2,
                "output_sha256": engines.digest([32, 248044]),
                "eos": True,
                "correct": True,
            }
            if kind == "kmmlu":
                row.update(first=True, letter="A")
            else:
                row.update(last_number=True, tagged=True)
            rows.append(row)
    return rows


def test_external_signals_do_not_claim_logits(monkeypatch):
    base = synthetic()
    actual = deepcopy(base)
    monkeypatch.setattr(
        holdout, "INPUT_SHA", check.ev.fingerprint([r["ids_sha256"] for r in base])
    )
    actual[256].update(
        correct=False, last_number=False, output_sha256=engines.digest([33, 248044])
    )
    stats = check.compare(actual, base)
    assert (
        stats["paired_math"]["correct"] == 99 and stats["paired_math"]["en_only"] == 1
    )
    assert stats["ko"]["cost"]["lost"]["answer"] == 1
    assert stats["ko"]["identical"] == 99 and stats["en"]["identical"] == 100
    assert "same_full_logits" not in stats["ko"]
    actual[256]["output_sha256"] = base[256]["output_sha256"]
    with pytest.raises(ValueError, match="Same output"):
        check.compare(actual, base)


def test_reject_mislabeled_or_truncated_math():
    row = synthetic()[-1]
    with pytest.raises(ValueError, match="termination"):
        check.row_valid(dict(row, eos=False), row)
    with pytest.raises(ValueError, match="numeric grade"):
        check.row_valid(dict(row, tagged=False), row)
    with pytest.raises(ValueError, match="Different test"):
        check.row_valid(dict(row, row=51), row)
