"""Validate totals, token boundaries, provenance and speculation without CUDA."""

from copy import deepcopy

import pytest

import engines
import qwengine_check as audit
import qwengine_run as driver


def sample():
    ids = [1, 2, 3]
    return {"n": 4, "ids": ids, "ids_sha256": engines.digest(ids)}


def result():
    return "QW_RESULT df 3 4 130 40 80 43 0 2 1 1 0 4 1 4 10 11 12 248046"


def test_process_protocol():
    row = sample()
    out, stats = driver.parse(result(), "df", row)
    assert out["output"] == [10, 11, 12, 248046]
    assert stats["output_sha256"] == engines.digest(out["output"])
    assert stats["accepted"] == 1 and stats["drafted"] == 4 and stats["eos"] is True
    summary = audit.stats([stats])
    assert summary["engine_decode_tok_s"] == 3e9 / 80
    assert summary["wall_tok_s"] == 4e9 / 130
    with pytest.raises(ValueError):
        audit.meter(stats, "base", row, 4)


@pytest.mark.parametrize(
    "field,value",
    [
        ("ttft_ns", 10),
        ("total_ns", 105),
        ("accepted", 5),
        ("speculative", 2),
        ("plain", 0),
        ("rounds", -1),
        ("reused", 1),
        ("lookups", 1),
        ("eos", 1),
        ("output_tokens", 5),
        ("ids_sha256", "0" * 64),
        ("prompt_tokens", 4093),
    ],
)
def test_reject_bad_measurement(field, value):
    row = sample()
    _, stats = driver.parse(result(), "df", row)
    stats[field] = value
    with pytest.raises(ValueError):
        audit.meter(stats, "df", row, 4)


@pytest.mark.parametrize(
    "line",
    [
        result().replace("QW_RESULT", "bad"),
        result().replace("df", "mtp"),
        result().rsplit(" ", 1)[0],
        result().replace("10 11 12", "248046 11 12"),
        result().replace("4 10 11 12 248046", "3 10 11 12"),
    ],
)
def test_reject_corrupt_finish(line):
    with pytest.raises(ValueError):
        driver.parse(line, "df", sample())


def test_checkpoints_match_the_vllm_controls():
    meta = {}
    spec = deepcopy(audit.settings(meta, "df"))
    assert (spec["target"], spec["draft"]) == (engines.VTARGET, engines.VDRAFT)
    assert len([p for p in spec["files"]["target"] if p.endswith(".safetensors")]) == 11
    assert "draft" not in audit.settings(meta, "mtp")["files"]
    assert audit.settings(meta, "base")["draft"] is None


def test_safetensors_are_content_hashes():
    files = audit.checkpoint_files()
    assert sum(k.endswith(".safetensors") for k in files["target"]) == 11
    assert files["target"]["model-00001-of-00011.safetensors"] == [
        4320101152,
        "566336d97ebfd9aeb83093cf024d40a73240790201dc6c4010e3aa442f189f63",
    ]
    assert files["draft"]["model.safetensors"] == [
        790326352,
        "50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d",
    ]
