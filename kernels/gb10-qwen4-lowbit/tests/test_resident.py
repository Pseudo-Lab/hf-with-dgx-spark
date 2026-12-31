"""Lifetime of optional prefill projections and independent mode selection."""

import sys
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import generate
import greedy_check


def test_configuration():
    assert greedy_check.settings("resident-mtauto") == ("mtauto", True, True)
    assert greedy_check.settings("screen-mtauto") == ("mtauto", True, False)
    assert greedy_check.settings("mtauto") == ("mtauto", False, False)
    assert greedy_check.RESIDENT == 3196059648
    with pytest.raises(ValueError):
        greedy_check.settings("resident-dfauto")
    args = SimpleNamespace(engine="classic", retain_prefill=True)
    api = SimpleNamespace(dense=SimpleNamespace(INT8_MODES=()))
    with pytest.raises(ValueError, match="stream engine"):
        generate.options(api, SimpleNamespace(), args)


@pytest.mark.parametrize("bits", [4, 8, 12])
def test_buffers(gb10, same, bits):
    data = torch.randn(1, 2048, 2048, device="cuda", dtype=torch.bfloat16)
    if bits == 12:
        packed = gb10.lossless.encode(data)
    elif bits == 8:
        packed = gb10.dense.symmetric.pack(data)
    else:
        packed = gb10.pack(data, bits, group=32)
    gb10.lanes.transform(packed)
    layer = gb10.PackedLinear(packed)
    names = set(layer.state_dict())
    x = torch.randn(1, 19, 2048, dtype=data.dtype, device=data.device)
    with ExitStack() as stack:
        size = gb10.dense.retain_prefill([layer], stack)
        b = layer._gb10_prompt_weight
        assert size == data.nbytes and not b.is_inference()
        assert names == set(layer.state_dict())
        same(b, packed.reference().view(2048, 2048))
        y = layer(x)
        one = layer(x[:, :1])
        with pytest.raises(ValueError, match="exists"):
            gb10.dense.retain_prefill([layer], stack)
    assert not hasattr(layer, "_gb10_prompt_weight")
    same(y, layer(x))
    same(one, layer(x[:, :1]))


def test_cleanup_on_error(gb10):
    x = torch.randn(1, 2048, 2048, dtype=torch.bfloat16, device="cuda")
    op = gb10.PackedLinear(gb10.lossless.encode(x))
    with pytest.raises(ValueError, match="exists"), ExitStack() as stack:
        gb10.dense.retain_prefill([op, op], stack)
    assert not hasattr(op, "_gb10_prompt_weight")
