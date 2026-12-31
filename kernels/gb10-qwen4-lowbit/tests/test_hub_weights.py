"""Check shape accounting, file coverage and draft isolation without network access."""

import json

import pytest

import hub_weights as h


def test_pinned_totals():
    d = h.ev.read(h.OUT)
    h.verify(d)
    assert d[h.PILCO]["summary"]["without_grams"] == 21_848_523_256
    assert d[h.CHIRON]["summary"]["expert_bpw"] == 4.50006103515625
    assert d[h.PILCO]["summary"]["expert_bpw"] == 4.15625
    d[h.PILCO]["files"].pop("model_extra_tensors.safetensors")
    with pytest.raises(ValueError, match="source"):
        h.metric(h.PILCO, d[h.PILCO])
    with pytest.raises(ValueError, match="manifest"):
        h.verify(d)


def test_classify_mtp_experts_before_ordinary_experts():
    key = "layers.0.mlp.experts.0.down_proj.qweight"
    assert h.kind("mtp." + key, "I32") == "draft"
    assert h.kind("model.language_model." + key, "I32") == "experts"
    assert h.dimensions(h.CHIRON, "down")["weight_scale"] == ("F8_E4M3", [2048, 32])
    assert h.dimensions(h.PILCO, "down")["qzeros"] == ("I32", [4, 256])
    with pytest.raises(ValueError):
        h.kind(
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight",
            "I32",
        )


@pytest.mark.parametrize(
    "change",
    [
        {"data_offsets": [2, 6]},
        {"data_offsets": [6, 10]},
        {"data_offsets": [4, 7]},
        {"dtype": "I64"},
        {"shape": [1, 1]},
        {"shape": [True, 2]},
    ],
)
def test_offsets_and_types(change):
    def pack(patch):
        obj = {
            "scale": {"dtype": "F32", "shape": [], "data_offsets": [0, 4]},
            "packed": {"dtype": "BF16", "shape": [2], "data_offsets": [4, 8], **patch},
        }
        return json.dumps(obj).encode()

    raw = pack({})
    assert len(h.inspect(raw, 16 + len(raw))) == 2
    with pytest.raises(ValueError, match="shard"):
        h.inspect(raw, len(raw) + 17)
    bad = pack(change)
    with pytest.raises(ValueError, match="Tensor"):
        h.inspect(bad, len(bad) + 16)
    with pytest.raises(ValueError, match="Duplicate"):
        h.inspect(b'{"name":{}, "name":{}}', 0)
