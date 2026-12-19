"""Reject malformed source caches and changes to the paired full-model proof."""

import copy
import hashlib
import importlib
import json
from types import SimpleNamespace

import pytest

import evidence as ev
import expert_model_check as check
import expert_widths


def test_headers(kernel, tmp_path):
    api = importlib.import_module(kernel.__name__ + ".expert_mix")
    assert kernel.load_expert_mix is api.load_expert_mix
    plan = {
        "plan": [[4, 4]] * 40,
        "group": 32,
        "compact": True,
        "ple_bits": 3,
        "dense": "hybrid",
    }

    def file(spec=plan, fmt=api.MICRO):
        return SimpleNamespace(
            metadata=lambda: {"format": fmt, "layout": json.dumps(spec)}
        )

    api.header(file())
    for f in (
        file(fmt="other"),
        file(plan | {"compact": False}),
        file(plan | {"plan": [[3, 4]] * 40}),
    ):
        with pytest.raises(ValueError):
            api.header(f)
    hashes = []
    paths = []
    for name in ("w3", "p4"):
        p = tmp_path / name
        p.write_bytes(name.encode())
        paths.append(p)
        hashes.append(hashlib.sha256(name.encode()).hexdigest())
    api.verify(paths, hashes)
    for bad in (
        hashes[::-1],
        hashes[:1],
        hashes + [hashes[0]],
        ["?" * 64] * 2,
        [None] * 2,
    ):
        with pytest.raises(ValueError):
            api.verify(paths, bad)
    for per in range(4):
        mask = [(i + per) % 4 for i in range(10240)]
        assert list(map(list, api.widths(mask))) == expert_widths.choices(mask)
    for bad in ([0] * 10239, [3] * 10240 + [4], [3] * 10239 + [True], [0.0] * 10240):
        with pytest.raises(ValueError):
            api.widths(bad)


@pytest.mark.parametrize("mode", check.MODES)
def test_all_eighty_calls(mode):
    counts = [0, 9, 256, 207] * 20
    ops = check.expected({"stats": {"p4_counts": counts}}, mode)
    assert len(ops) == 402
    names = [x for x in ops if "tiles_" in x or "capture_tiled_" in x]
    if mode == "oracle":
        assert names == ["capture_tiled_up", "capture_tiled_down"] * 40
    else:
        assert (
            names
            == ["w3_tiles_up", "mixed_tiles_down", "p4_tiles_up", "mixed_tiles_down"]
            * 20
        )


@pytest.mark.parametrize(
    "field", ["hashes", "mask", "restored", "traces", "results", "cache", "moves"]
)
def test_equal_answers_are_insufficient(field):
    source = ev.read(ev.OUT / "reference.json")
    label = ev.read(ev.OUT.parent / "holdout/reference.json")["results"][0]
    key = next(iter(ev.CASES))
    d = {
        "hashes": ["a", "b"],
        "mask": "c",
        "restored": ["bits"],
        "traces": source["traces"],
        "results": [label],
        "moves": {},
        "cache": [
            {
                "state": copy.deepcopy(source["traces"][key]["cache"]),
                "n": ev.CASES[key][0] + 127,
            }
        ],
    }
    clone = copy.deepcopy(d)
    assert check.proof(d, clone)["raw_fp32"] == ev.V * label["length"]
    if field == "results":
        clone[field][0]["logits_sha256"] = "0" * 64
    elif field == "cache":
        clone[field][0]["state"]["keys"]["sha256"] = "1" * 64
    else:
        clone[field] = None
    with pytest.raises(ValueError, match="Different " + field):
        check.proof(d, clone)
