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


def test_shorter_qsa_graph_shares_rows(kernel):
    group = object.__new__(kernel.independent.Group)
    group.width = 7
    group.device = torch.device("cpu")
    names = ("keys", "values", "groups", "tail")
    for i, field in enumerate(names):
        setattr(group, field, torch.zeros(7, 4, 8 + i))
    small = group.leading(2)
    assert small.width == 2 and group.width == 7
    for field in names:
        part = getattr(small, field)
        full = getattr(group, field)
        assert part.data_ptr() == full.data_ptr() and part.is_contiguous()
        part.fill_(3)
        assert torch.all(full[:2] == 3) and torch.all(full[2:] == 0)
    for bad in (None, True, 1, 8, 2.0):
        with pytest.raises(ValueError):
            group.leading(bad)
