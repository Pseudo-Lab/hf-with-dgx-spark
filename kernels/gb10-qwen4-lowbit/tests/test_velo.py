"""Validate both streaming pieces and independent non-streamed text."""

import json
import sys
from copy import deepcopy
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import velo_probe as server
import velo_score as score


def observation():
    ids = [18, 157, 99]
    data = ["\ufffd", "\ufffd", "x", ""]
    case = {"ids": ids, "n": 4, "ids_sha256": server.fingerprint(ids)}
    row = {
        "pieces": data,
        "replacements": 2,
        "pieces_sha256": server.fingerprint(data),
        "prompt_tokens": 3,
        "ids_sha256": case["ids_sha256"],
        "output_tokens": 4,
        "stop": "length",
        "total_ms": 80.0,
        "ttft_ms": 50.0,
        "decode_tok_s": 100.0,
    }
    return case, row


def test_public_allowlist():
    case, row = observation()
    reduced = score.extract(case, dict(row, private="sensitive"), True, True)
    assert "private" not in reduced and "pieces" not in reduced and "ids" not in reduced
    assert score.agree(row["pieces"], row["pieces"])["common_prefix_pieces"] == 4
    assert score.agree(row["pieces"], ["\ufffd", ""])["common_prefix_pieces"] == 1
    assert score.agree(row["pieces"], row["pieces"][:2])["common_prefix_pieces"] == 2
    claim = {"text": "private", "text_sha256": server.fingerprint("private")}
    quality = score.extract(case, dict(row, **claim))
    assert "private" not in json.dumps(quality)
    assert "text" not in quality and "pieces" not in quality


def test_whole_text_handles_split_utf8_and_private_bytes():
    case, row = observation()
    case["n"] = row["output_tokens"] = 128
    text = "서울 한글"
    row.update(text=text, text_sha256=server.fingerprint(text))
    report = score.complete(case, row, text)
    assert score.validate_complete(report)
    assert report["replacements"] == 0 and report["characters"] == len(text)
    assert text not in str(report) and "text" not in report
    other = score.complete(case, row, text + "!")
    assert not score.validate_complete(other)
    assert other["common_prefix_characters"] == len(text)
    with pytest.raises(ValueError):
        score.validate_complete(dict(other, reference_characters=len(text)))
    with pytest.raises(ValueError):
        score.validate_complete(dict(report, replacements=9999))


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("pieces", ["x", "x", "x", "x"]),
        ("pieces_sha256", "b" * 64),
        ("ids_sha256", "a" * 64),
        ("prompt_tokens", 1),
        ("output_tokens", 3),
        ("total_ms", 79.98),
        ("total_ms", float("inf")),
        ("ttft_ms", float("nan")),
        ("decode_tok_s", 0),
        ("stop", "aborted"),
    ],
)
def test_damaged_stream(key, value):
    case, row = observation()
    row[key] = value
    with pytest.raises(ValueError):
        score.extract(case, row, True, True)


def test_variable_timing():
    _, row = observation()
    rows = [deepcopy(row) for _ in range(3)]
    for r in rows:
        r["stop"] = "stop"
    rows[1]["pieces_sha256"] = "d" * 64
    assert not score.timing(rows)["stable_pieces"]
    with pytest.raises(ValueError):
        score.timing(rows, fixed=True)
    with pytest.raises(ValueError):
        score.timing(rows[:2])


@pytest.mark.parametrize("variant", server.VARIANTS)
def test_reject_driver_and_smoke(variant):
    meta = {
        "variant": variant,
        "config": server.config(variant),
        "smoke": False,
        "workload": score.INPUT,
        "runner_sha256": server.sha(Path(server.__file__)),
    }
    assert score.checked_meta(meta) == meta
    with pytest.raises(ValueError):
        score.checked_meta(dict(meta, smoke=True))
    with pytest.raises(ValueError):
        score.checked_meta(dict(meta, runner_sha256="c" * 64))
    meta["config"]["flags"].pop()
    with pytest.raises(ValueError):
        score.checked_meta(meta)


def test_compare_visible_text_is_separate_from_stop_and_length():
    _, a = observation()
    a.update(tag="tag", kind="code", input_sha256="1" * 64)
    b = dict(a, stop="stop")
    assert score.paired_strings([a], [b], "pieces_sha256") == {
        "n": 1,
        "same": 1,
        "same_stop_length": 0,
    }
    assert not score.paired_strings(
        [a], [dict(a, pieces_sha256="2" * 64)], "pieces_sha256"
    )["same"]
    with pytest.raises(ValueError):
        score.paired_strings([a], [dict(b, tag="other")], "pieces_sha256")
    with pytest.raises(ValueError):
        score.paired_strings([a], [dict(b, ids_sha256="1" * 64)], "pieces_sha256")
    with pytest.raises(ValueError):
        score.paired_strings([a], [], "pieces_sha256")
