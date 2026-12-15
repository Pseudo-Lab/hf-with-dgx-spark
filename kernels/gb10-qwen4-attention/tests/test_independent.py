"""The extra CUDA grid dimension separates requests, not sequence positions."""

import pytest
import torch


@pytest.mark.parametrize("n", range(2, 9))
@torch.inference_mode()
def test_private_gdn_updates(gb10, kernel, same, n):
    def bf(*shape):
        return torch.randn(*shape, device="cuda", dtype=torch.bfloat16)

    window = kernel.window
    weight = bf(8192, 1, 4)
    coeff = (
        torch.rand(128, 32, device="cuda"),
        torch.randint(128, (65536,), dtype=torch.int32, device="cuda"),
    )
    tables = kernel.tables.lookup(torch.device("cuda", torch.cuda.current_device()))
    h = bf(n, 8192, 4)
    s = torch.randn(n, 32, 128, 128, device="cuda")
    href, sref = h.clone(), s.clone()
    for turn in range(3):
        qkv = bf(n, 1, 8192)
        if turn == 1:
            qkv[-1].fill_(0)
        ab = bf(n, 2, 32)
        result = window.independent(qkv, ab, weight, h, s, coeff, tables)
        reference = []
        for a in range(n):
            j = slice(a, a + 1)
            z, snap = window.advance(
                qkv[j], ab[j], weight, href[j], sref[j], coeff, tables
            )
            assert not snap
            reference.append(z)
        same(result, torch.cat(reference))
        same(h, href)
        same(s, sref)
    for bad in [s[:1], s.transpose(-1, -2), s.half()]:
        with pytest.raises(ValueError):
            window.independent(qkv, ab, weight, h, bad, coeff, tables)
    with pytest.raises(ValueError):
        window.independent(qkv, ab, weight, h[:1].expand_as(h), s, coeff, tables)
