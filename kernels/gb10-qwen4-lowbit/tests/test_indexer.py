from importlib import import_module
from types import SimpleNamespace

import pytest
import torch


@pytest.mark.parametrize("d", (1, 2, 3, 4, 5, 6, 7, 8))
@torch.inference_mode()
def test_full_index_projection(gb10, same, d):
    def linear(rows):
        y = torch.nn.Linear(
            2048, rows, bias=False, device="cuda", dtype=torch.bfloat16
        ).eval()
        y.weight.normal_()
        return y

    module = SimpleNamespace(
        k_proj=linear(512),
        v_proj=linear(512),
        indexer=SimpleNamespace(index_qk_proj=linear(640)),
    )
    x = torch.randn(d, 1, 2048, device="cuda", dtype=torch.bfloat16)
    for ranked in (True, False):
        kv, index = import_module(".moe", gb10.__name__).projections(module, x, ranked)
        for i in range(d):
            same(
                kv[i : i + 1], torch.cat([module.k_proj(x[i]), module.v_proj(x[i])], -1)
            )
            expected = module.indexer.index_qk_proj(x[i])
            same(index[i : i + 1], expected if ranked else expected[..., 512:])
