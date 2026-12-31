"""Local KREW example checks require no model or network."""

import json
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import verify_example as example


def test_signed_zero_is_not_equal():
    scores = torch.zeros(1, 248320)
    ids = [123]
    baseline = example.fingerprints(ids, scores)
    scores[0, -1] = -0.0
    changed = example.fingerprints(ids, scores)
    assert baseline[0] == changed[0] and baseline[1] != changed[1]
    assert example.fingerprints([124], scores)[0] != baseline[0]


def test_logit_count_and_dtype():
    scores = torch.zeros(1, 248320)
    for invalid in (scores[:, :-1], scores.bfloat16(), scores.expand(2, -1)):
        with pytest.raises(ValueError, match="FP32"):
            example.fingerprints([1], invalid)


@pytest.mark.parametrize(
    "field", ["generated_ids", "text", "matches", "thinking", "order", "omission"]
)
def test_verify_chat_skips_only_timing(monkeypatch, tmp_path, field):
    rows = [
        {"text": "예시", "generated_ids": [i], "thinking": False, "matches": 0}
        for i in range(2)
    ]
    monkeypatch.setattr(example, "CHATS", tuple(map(example.digest, rows)))
    path = tmp_path / "chat.jsonl"

    def check():
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        example.check_chat(path)

    check()
    rows[0].update(ttft_seconds=0.1, decode_tok_s=1.0, total_seconds=1.1)
    check()
    if field == "order":
        rows.reverse()
    elif field == "omission":
        rows.pop()
    else:
        rows[0][field] = None
    with pytest.raises(ValueError):
        check()


@pytest.mark.parametrize("invalid", [None, False, 1, "true"])
def test_projection_flag_is_explicit_per_request(monkeypatch, tmp_path, invalid):
    rows = [{"text": "첫째"}, {"text": "둘째"}]
    monkeypatch.setattr(example, "CHATS", tuple(map(example.digest, rows)))
    path = tmp_path / "chat.jsonl"

    def write():
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))

    write()
    with pytest.raises(ValueError, match="request 1"):
        example.check_chat(path, rust_attn_proj=True)
    for row in rows:
        row["rust_attn_proj"] = True
    write()
    example.check_chat(path, rust_attn_proj=True)
    with pytest.raises(ValueError, match="CLI output"):
        example.check_chat(path)
    rows[1]["rust_attn_proj"] = invalid
    write()
    with pytest.raises(ValueError, match="request 2"):
        example.check_chat(path, rust_attn_proj=True)


def test_rust_attn_proj_is_a_chat_option(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(
        sys, "argv", ["verify_example.py", str(tmp_path), "--rust-attn-proj"]
    )
    with pytest.raises(SystemExit) as e:
        example.main()
    assert e.value.code == 2
    assert "--rust-attn-proj requires --chat" in capsys.readouterr().err
