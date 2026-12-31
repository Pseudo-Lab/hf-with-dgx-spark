"""The two opt-in CLI modes differ only in the requested source of weights."""

import json

import pytest

import verify_channel4 as cli


def row():
    return {
        "profile": "channel4",
        "ttft_seconds": 1.0,
        "decode_tok_s": 3.0,
        "total_seconds": 2.0,
        "text": "example",
        "matches": 4,
        "generated_ids": [1, 2],
    }


@pytest.mark.parametrize("prefix", [None, 32768])
def test_both_sources(tmp_path, monkeypatch, prefix):
    obj = row()
    if prefix:
        obj.update(draft_ko_prefix=prefix)
    items = [obj, obj | {"matches": 5}]
    monkeypatch.setitem(
        cli.EXAMPLES,
        prefix,
        [cli.digest(cli.stable(q, cached=False, prefix=prefix)) for q in items],
    )
    path = tmp_path / "chat.jsonl"

    def write(rows):
        path.write_text("\n".join(map(json.dumps, rows)))

    write(items)
    cli.verify(path, cached=False, prefix=prefix)
    write([v | {"profile": "user-cache", "ttft_seconds": 0.34} for v in items])
    cli.verify(path, cached=True, prefix=prefix)
    with pytest.raises(ValueError):
        cli.verify(path, cached=False, prefix=prefix)
    for changed in (
        items[:1],
        items[::-1],
        [obj | {"generated_ids": [1, 3]}, items[1]],
        [obj | {"matches": 3}, items[1]],
    ):
        write(changed)
        with pytest.raises(ValueError):
            cli.verify(path, cached=False, prefix=prefix)


@pytest.mark.parametrize("bad", [None, False, 0, float("nan"), -0.01, float("inf")])
def test_timing(bad):
    with pytest.raises(ValueError):
        cli.stable(row() | {"decode_tok_s": bad}, cached=False, prefix=None)
