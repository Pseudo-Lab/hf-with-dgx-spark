"""CPU checks for streamed audits and explicit decoder mode selection."""

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import accuracy
import generate
import wiki_trace


@pytest.mark.parametrize("n", (103, 8191, 65536, 131072, 131073))
def test_entire_bf16_domain_across_hash_boundaries(n):
    # All 65536 raw codes including nonfinite values, subnormals and signed zero.
    raw = torch.arange(65536).short().view(torch.bfloat16).view(256, 256)
    buffer = torch.empty(n, dtype=torch.uint8)
    for x in (raw, raw.T, raw[1:, 3:].float()):
        expected = accuracy.checksum(x)
        assert wiki_trace.digest(x, buffer) == expected
    raw.view(torch.int16)[-1, -1] = 0
    assert wiki_trace.digest(raw, buffer) == accuracy.checksum(raw)


def config(mode="auto", **options):
    args = {
        "engine": mode,
        "root": Path("target"),
        "mtp": None,
        "dflash": None,
        "dflash_depth": None,
        "adaptive": False,
    }
    return SimpleNamespace(**(args | options))


def kernel():
    api = Mock()
    api.dense.INT8_MODES = ("int8", "mixer", "hybrid", "recurrent")
    return api


@pytest.mark.parametrize("dense", ("extended", "mixer", "int8", "hybrid", "recurrent"))
def test_prepare_before_draft(dense):
    model = SimpleNamespace(_gb10_dense=dense)
    api = kernel()
    assert generate.options(api, model, config()) == {
        "accelerated": True,
        "draft": None,
    }
    api.prepare_.assert_called_once_with(model)
    api.interleave_.assert_not_called()
    api.load_mtp.assert_not_called()
    api.load_dflash.assert_not_called()

    api = kernel()
    kw = generate.options(api, model, config(mtp=2))
    api.load_mtp.assert_called_once_with(Path("target"), depth=2)
    assert kw["draft"] is api.load_mtp.return_value

    api = kernel()
    kw = generate.options(api, model, config(dflash=Path("weights"), adaptive=True))
    api.load_dflash.assert_called_once_with(
        Path("target"), Path("weights"), depth=7, adaptive=True
    )
    assert kw["draft"] is api.load_dflash.return_value

    api = kernel()
    assert generate.options(api, model, config("classic")) == {
        "accelerated": False,
        "draft": None,
    }
    api.prepare_.assert_not_called()
    api.interleave_.assert_called_once_with(model)


@pytest.mark.parametrize("dense", (None, "head", "delta", "all"))
def test_incomplete_projections_cannot_draft(dense):
    model = SimpleNamespace(_gb10_dense=dense)
    api = kernel()
    with pytest.raises(ValueError):
        generate.options(api, model, config("stream"))
    with pytest.raises(ValueError):
        generate.options(api, model, config(mtp=1))
    with pytest.raises(ValueError):
        generate.options(api, model, config(dflash=Path("weights")))
    api.prepare_.assert_not_called()
    api.interleave_.assert_not_called()
    api.load_mtp.assert_not_called()
    api.load_dflash.assert_not_called()
    assert not generate.options(api, model, config())["accelerated"]
    api.interleave_.assert_called_once_with(model)
