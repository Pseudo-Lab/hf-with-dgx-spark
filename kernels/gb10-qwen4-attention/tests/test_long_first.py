"""Verify long-first QSA on live positions and a single captured graph."""

import pytest
import torch


def test_scope(kernel):
    api = kernel.independent.grouped
    assert api._CUTOFF.get() is None
    with pytest.raises(ValueError), kernel.long_first(1):
        pass
    with pytest.raises(ZeroDivisionError), kernel.long_first():
        assert api._CUTOFF.get() == 512
        with kernel.long_first(False):
            assert api._CUTOFF.get() is None
        assert api._CUTOFF.get() == 512
        raise ZeroDivisionError
    assert api._CUTOFF.get() is None
    for v in (-1, 0, 32, 513, True, 512.0):
        with pytest.raises(ValueError, match="threshold"):
            api._run(None, None, None, None, rust=True, cutoff=v)


@torch.inference_mode()
@pytest.mark.parametrize("cutoff", [512, 2048])
def test_partition(gb10, kernel, same, cutoff):
    dev = torch.device("cuda", torch.cuda.current_device())

    def bf(*dims):
        return torch.randn(*dims, device=dev, dtype=torch.bfloat16)

    g = kernel.independent.grouped
    q = bf(32, 1, 16, 256)
    k, v = bf(32, 2, 2048, 256), bf(32, 2, 2048, 256)
    q[0].fill_(-0.0)
    q[4].mul_(2.0**-124)
    v[9].mul_(2.0**-128)
    g.qualify(k)
    p = torch.arange(32, device=dev, dtype=torch.int64)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=side):
            out = g._run(q, k, v, p, rust=True, cutoff=cutoff, inspect=True)
        # Both extremes, every possible number of long sequences,
        # all bits alternating and a highly nonuniform permutation.
        index = torch.arange(32, device=dev, dtype=torch.int64)
        sets = [
            torch.where(
                (index * 21 + 5) % 32 < i,
                512 + ((index * 117) % 1536),
                511 - (index * 97) % 512,
            )
            for i in range(33)
        ]
        sets.extend(
            (index % 2 + 511, torch.full_like(index, 2047), torch.zeros_like(index))
        )
        for lengths in sets:
            p.copy_(lengths)
            v.normal_()
            k.normal_()
            v[6].fill_(-0.0)
            k[18].mul_(15.0)
            dead = (
                torch.arange(2048, device=dev)[None, None, :, None]
                > p[:, None, None, None]
            )
            v.masked_fill_(dead, float("nan"))
            k.masked_fill_(dead, float("nan"))
            ref = g._run(q, k, v, p, rust=False, inspect=True)
            graph.replay()
            assert torch.isfinite(out[-1]).all().item()
            for a, b in zip(out, ref, strict=True):
                same(a, b)
    torch.cuda.current_stream().wait_stream(side)
