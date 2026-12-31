"""Unit checks for public NVFP4 runs, fixed prompt identities and byte counts."""

import json
import sys
from copy import deepcopy
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import community_summary as cs
import engines as e
import evidence as ev
import nv_payload as nv
import quick_suite as qs


def quick_fixture():
    data = {"source": qs.SOURCE, "sha256": qs.DIGEST, "cases": {}}
    for name, (n, inputs, text) in qs.INPUTS.items():
        row = {
            "prompt_tokens": n,
            "ids_sha256": inputs,
            "input_sha256": text,
            "output_tokens": 101,
            "output_sha256": "a" * 64,
            "stop": "stop",
            "ttft_ms": 100.0,
            "total_ms": 1110.0,
            "decode_tok_s": 100.0,
        }
        data["cases"][name] = [deepcopy(row) for _ in range(3)]
    return data


def test_external_quick_keeps_unequal_generations():
    data = quick_fixture()
    data["cases"]["prose"][-1]["output_sha256"] = "b" * 64
    out = cs.quick(data)
    assert not out["prose"]["stable"] and out["code"]["stable"]
    assert out["code"]["e2e_tok_s"] == pytest.approx(101 / 1.11)
    data["cases"]["code"].pop()
    with pytest.raises(ValueError, match="repetitions"):
        cs.quick(data)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("prompt_tokens", 0),
        ("ids_sha256", "0" * 64),
        ("stop", "length"),
        ("total_ms", 1099),
        ("output_sha256", "abcd"),
        ("decode_tok_s", float("inf")),
    ],
)
def test_quick_rejects_damaged_record(field, value):
    data = quick_fixture()
    data["cases"]["prose"][1][field] = value
    with pytest.raises(ValueError):
        cs.quick(data)


def test_artifact_spans(tmp_path):
    path = tmp_path / "weights"

    def item(dt, begin, end, elements):
        return {"dtype": dt, "shape": [elements], "data_offsets": [begin, end]}

    contents = {
        "model.language_model.layers.0.mlp.experts.block": item("U8", 0, 8, 8),
        "__metadata__": {"id": "test"},
        "mtp.layer": item("BF16", 12, 14, 1),
        "model.visual.patch": item("BF16", 8, 12, 2),
        "ngram_embedding": item("F8_E4M3", 14, 15, 1),
    }

    def serialize():
        data = json.dumps(contents).encode()
        path.write_bytes(len(data).to_bytes(8, "little") + data + bytes(15))

    serialize()
    assert nv.spans(path, "target") == {
        "experts/U8": 8,
        "vision/BF16": 4,
        "mtp/BF16": 2,
        "ple/F8_E4M3": 1,
    }
    assert nv.spans(path, "draft")["draft/BF16"] == 6
    contents["mtp.layer"]["data_offsets"] = [11, 13]
    serialize()
    with pytest.raises(ValueError, match="overlap"):
        nv.spans(path, "target")
    contents["mtp.layer"]["shape"] = [2]
    serialize()
    with pytest.raises(ValueError, match="offsets"):
        nv.spans(path, "target")
    path.write_bytes((10**9).to_bytes(8, "little"))
    with pytest.raises(ValueError, match="Header"):
        nv.spans(path, "target")


def test_fast_guard(tmp_path):
    target = tmp_path / e.FAST_WEIGHTS
    target.mkdir()
    with pytest.raises(ValueError, match="depth 12"):
        e.fast_profile(target, tmp_path / "recipe", 7)
    with pytest.raises(ValueError, match="Incomplete W3"):
        e.fast_profile(target, tmp_path / "recipe", 12)


def test_w3_provenance():
    setup = {
        "engine": "hibana-fast",
        "revision": e.HTARGET,
        "version": e.FAST_COMMIT,
        "draft": e.HDRAFT,
        "profile": "fast",
        "recipe_sha256": e.FAST_RECIPE,
        "settings_revision": e.TAPS,
        "w3_revision": e.FAST_WEIGHTS,
        "w3_manifest": e.FAST_MANIFEST,
        "depth": 12,
        "pool_tokens": 16384,
        "moe_budget": [20, 64],
        "edge_layers": 4,
        "draft_vocab": 98304,
        "expert": "w3",
        "trunk": "nvfp4",
        "ngram": "6:15",
        "vision": False,
        "ssd": False,
    }
    row = {
        "setup": setup,
        "gpu": "NVIDIA GB10",
        "workload": "1" * 64,
        "scorer_sha256": cs.sha(cs.HERE / "grading.py"),
        "script_sha256": cs.sha(cs.HERE / "engines.py"),
    }
    cs.validate_mode(row, "hibana-fast-12", True)
    for key, value in [
        ("revision", e.VTARGET),
        ("edge_layers", 2),
        ("moe_budget", [20, 48]),
        ("profile", "exact"),
        ("recipe_sha256", "0" * 64),
    ]:
        with pytest.raises(ValueError, match="W3"):
            cs.validate_mode(
                dict(row, setup=dict(setup, **{key: value})), "hibana-fast-12", True
            )


def test_checked_weights():
    data = ev.read(nv.OUTPUT)
    summary = nv.check(data)
    assert summary["gptq_expert_bpw"] == 3.28125
    assert summary["source_text_bpw"] > summary["source_expert_bpw"] > 4.5
    data["records"][e.HTARGET]["tensors"]["buffers/I64"] -= 1
    with pytest.raises(ValueError, match="Corrupted"):
        nv.check(data)
    with pytest.raises(ValueError, match="layout"):
        nv.summarize(data)
