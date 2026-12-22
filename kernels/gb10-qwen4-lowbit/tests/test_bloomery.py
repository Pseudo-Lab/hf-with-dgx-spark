"""Verify record integrity and GGUF block rounding without starting a server."""

import json
from copy import deepcopy

import numpy as np
import pytest

import bloomery_check as audit
import bloomery_draft as draft
import bloomery_run as driver
import engines


def row():
    xs = [2, 3, 4]
    return {"ids": xs, "ids_sha256": engines.digest(xs), "n": 6}


def response():
    return {
        "prompt": row()["ids"],
        "stop": True,
        "truncated": False,
        "stopped_word": False,
        "tokens_evaluated": 3,
        "tokens_predicted": 4,
        "tokens": [9, 8, 7, 248046],
        "stopped_limit": False,
        "stopped_eos": True,
        "generation_settings": {"seed": 741, "temperature": 0, "repeat_penalty": 1.0},
        "timings": {
            "n_ctx": 32768,
            "prompt_n": 3,
            "prompt_ms": 45.125,
            "predicted_n": 4,
            "predicted_ms": 33.75,
            "draft_n": 7,
            "draft_n_accepted": 2,
            "cache_n": 0,
        },
    }


def test_complete_stream(monkeypatch):
    chunks = (
        b"",
        b"data: " + json.dumps({"prompt_progress": {}, "stop": False}).encode(),
        b'data: {"content":"first","stop":false}',
        b"data: " + json.dumps(response()).encode(),
    )
    stamps = iter([2000, 50001000, 82001000])
    monkeypatch.setattr(driver.time, "perf_counter_ns", lambda: next(stamps))
    record, elapsed, first = driver.events(chunks, 1000)
    sample, m = driver.parse(record, "df", row(), elapsed, first)
    assert sample["output"] == [9, 8, 7, 248046] and m["accepted"] == 2
    assert m["first_event_ns"] == 50000000 and sample["total_ms"] == 82
    assert m["prefill_ns"] == 45125000
    assert audit.stats([m])["wall_tok_s"] == 4e9 / 82e6
    assert audit.stats([m])["server_tok_s"] == 4e9 / 33750000
    with pytest.raises(ValueError, match="draft policy"):
        audit.meter(m, "base", row(), 6)


@pytest.mark.parametrize(
    "k,value",
    [
        ("prompt", [4, 3, 2]),
        ("stop", False),
        ("truncated", True),
        ("tokens_evaluated", 4),
        ("tokens_predicted", 7),
        ("stopped_limit", True),
        ("stopped_word", True),
        ("tokens", [4, 248046, 5, 8]),
        ("tokens", [4, 5, 6, 7]),
        ("n_ctx", 4096),
        ("prompt_n", 4),
        ("predicted_n", 2),
        ("cache_n", 1),
        ("draft_n_accepted", 6),
        ("draft_n", -1),
        ("draft_off", "ignore_eos"),
        ("prompt_ms", float("nan")),
        ("predicted_ms", 98),
    ],
)
def test_refuse_corrupt_request(k, value):
    r = response()
    if k in r:
        r[k] = value
    else:
        r["timings"][k] = value
    with pytest.raises(ValueError):
        driver.parse(r, "df", row(), 82000000, 50000000)


def test_do_not_use_text_to_retokenize():
    opts = driver.request(row(), audit.settings("df"))
    assert opts["return_tokens"] is True and opts["prompt"] == row()["ids"]
    assert opts["temperature"] == 0 and opts["cache_prompt"] is False
    assert "ignore_eos" not in opts
    with pytest.raises(ValueError, match="final"):
        driver.events([b"data: [DONE]"], 0)


def test_q8_ties_and_signs():
    x = np.zeros((2, 32), np.float32)
    x[0, :9] = [127, -127, -0.0, 0.5, -0.5, 1.5, -1.5, 62.5, -62.5]
    y = draft.q8(x)
    assert y.shape == (2, 34)
    assert y[0, :2].tobytes() == np.float16(1).tobytes()
    assert y[0, 2:11].view(np.int8).tolist() == [127, -127, 0, 1, -1, 2, -2, 63, -63]
    assert not y[1].any()
    with pytest.raises(ValueError, match="32-wide"):
        draft.q8(x[:, :31])


def test_unmodified_nvfp4_shards_and_separate_draft():
    setup = deepcopy(audit.settings("df"))
    expected = audit.qw.FILES["target"]
    assert {k: setup["files"][k] for k in expected} == expected
    assert audit.settings("base")["draft_gguf"] is None
    assert audit.settings("base")["draft_mode"] == "off"
    assert setup["draft_gguf"] == audit.Q8
    assert setup["draft_source"] == draft.DRAFT
    assert len(set(draft.NAMES.values())) + 5 * len(set(draft.LAYER.values())) == 81
