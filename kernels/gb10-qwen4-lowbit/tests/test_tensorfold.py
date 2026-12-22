"""Sanity tests independent of user data, GPU and TensorFold."""

import pytest

import evidence as ev
import tensorfold_files as assets
import tensorfold_score as check


def case():
    return {
        "scope": "public",
        "key": "tag",
        "rep": 1,
        "prompt_tokens": 40,
        "limit": 512,
        "output_tokens": 101,
        "ids_sha256": "1" * 64,
        "output_sha256": "0" * 64,
        "stop": "stop",
        "total_ms": 1031.0,
        "stats": {
            "prefill_s": 0.03,
            "decode_s": 1.0,
            "decode_tps": 100.0,
            "cached": 0,
            "rounds": 42,
            "drafted": 74,
            "accepted": 58,
        },
    }


def test_rate():
    obs = case()
    check.row_check(obs)
    alt = case()
    alt["total_ms"] = 1280.0
    alt["stats"].update(decode_s=1.25, decode_tps=80.0)
    check.row_check(alt)
    assert check.same(obs, alt)
    result = check.rates([obs, alt])
    assert result["server_decode"] == 90
    assert result["wall"] == pytest.approx(202000 / 2311)
    assert result["mean_commit"] == pytest.approx(100 / 42)
    assert "ttft_ms" not in result


@pytest.mark.parametrize(
    "field,value",
    [
        ("cached", 1),
        ("decode_tps", 101),
        ("decode_s", 1.0003),
        ("prefill_s", 0.04),
        ("rounds", -1),
        ("rounds", True),
        ("drafted", 22),
        ("other", 0),
        ("prefill_s", float("nan")),
    ],
)
def test_bad_stats(field, value):
    row = case()
    row["stats"][field] = value
    with pytest.raises(ValueError):
        check.row_check(row)


@pytest.mark.parametrize(
    "field,value",
    [
        ("prompt_tokens", True),
        ("limit", 32),
        ("output_sha256", "bad"),
        ("output_tokens", 0),
        ("stop", "length"),
        ("tokens", [3]),
        ("text", "secret"),
        ("total_ms", float("inf")),
    ],
)
def test_invalid_result(field, value):
    row = case()
    row[field] = value
    with pytest.raises(ValueError):
        check.row_check(row)


def test_stop_at_first_end_token():
    row = case()
    ids = [1, 2]
    h = ev.fingerprint(ids)
    row.update(tokens=[4] * 100 + [ev.EOS[0]], ids_sha256=h, prompt_tokens=len(ids))
    task = ("public", "tag", 1, {"ids": ids, "ids_sha256": h, "n": 512})
    result = check.grade(row, task, None, None)
    assert "tokens" not in result and result["output_sha256"] == ev.fingerprint(
        row["tokens"]
    )
    row["tokens"][10] = ev.EOS[1]
    with pytest.raises(ValueError):
        check.grade(row, task, None, None)


def test_require_full_pair():
    d = {**check.metadata(), "mode": "bare", "records": [case()]}
    with pytest.raises(ValueError, match="workloads"):
        check.validate(d, "bare")
    d["config"]["workload"] = "4" * 64
    with pytest.raises(ValueError, match="source"):
        check.validate(d, "bare")


def test_confirm_whole_snapshot():
    assert not assets.subset("helper.py")
    assert not assets.subset("dense/vision-bf16.safetensors")
    assert assets.subset("ple/exlr8-ple-L001.bin")
    with pytest.raises(ValueError):
        assets.checked({"id": assets.MODEL, "sha": assets.REVISION, "files": {}})
