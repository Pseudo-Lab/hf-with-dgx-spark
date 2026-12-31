"""Test the community workload manifest without credentials, CUDA or checkpoints."""

import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import evidence as ev
import input_grid as grid


class Local:
    def apply_chat_template(self, messages, **kwargs):
        assert kwargs == {
            "tools": messages[0].get("tools"),
            "enable_thinking": False,
            "tokenize": True,
            "add_generation_prompt": True,
            "return_dict": True,
        }
        return {"input_ids": [messages[0]["id"], 2, 1]}


def inputs(folder, monkeypatch):
    tasks = []
    for i, group in enumerate(("CODE", "MATH", "CHAT", "TOOL") * 4):
        tools = [{"name": "unused"}] if group == "TOOL" else None
        tasks.append(
            {
                "id": f"p{i}",
                "messages": [{"id": i, "tools": tools}],
                "tools": tools,
                "type": group,
            }
        )
    for key, data in zip(grid.SOURCES, ({"prompts": tasks}, [{"id": 16}]), strict=True):
        raw = json.dumps(data).encode()
        (folder / key).write_bytes(raw)
        monkeypatch.setitem(grid.SOURCES, key, ("", hashlib.sha256(raw).hexdigest()))


def test_refuse_changed_input(tmp_path, monkeypatch):
    inputs(tmp_path, monkeypatch)
    for file in tmp_path.iterdir():
        b = file.read_bytes()
        file.write_bytes(b + b" ")
        with pytest.raises(ValueError, match="Unexpected bytes"):
            grid.load(tmp_path)
        file.write_bytes(b)


def test_ids_tools_and_limits(tmp_path, monkeypatch):
    inputs(tmp_path, monkeypatch)
    rows = [x[-1] for x in grid.grid(Local(), tmp_path)]
    assert [x["max_tokens"] for x in rows] == [1024, 1024, 512, 512] * 4 + [8192]
    assert len({x["ids_sha256"] for x in rows}) == 17
    monkeypatch.setattr(grid, "EXPECTED", ev.fingerprint(rows))
    grid.audit(rows)
    for broken in (
        rows[::-1],
        rows[:-1],
        rows + rows,
        [{**rows[0], "max_tokens": 1}, *rows[1:]],
    ):
        with pytest.raises(ValueError, match="Different prompt"):
            grid.audit(broken)
