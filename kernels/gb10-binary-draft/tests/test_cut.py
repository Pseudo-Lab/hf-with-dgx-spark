"""Top-128 membership and order on one pinned CUDA BF16 vocabulary row."""

import pytest
import torch

from oracle import cut_cases, cut_reference, expected

SIZES = (15296, 23488, 39840, 72480, 248320)


@pytest.mark.parametrize("m", SIZES)
def test_single(gpu, m):
    w = torch.randn((m, 2048), dtype=torch.bfloat16, device="cuda")
    w[:2].zero_()
    w[2, ::3] = -0.0
    module = gpu.prepare_binary_draft(w, single_row=True)
    original = gpu.prepare_binary_draft(w)
    assert original.nbytes == module.nbytes == m * 288
    x = torch.randn((4, 2048), dtype=w.dtype, device=w.device)
    x[1].zero_()
    x[2].fill_(-4.5)
    x[2, ::256] = 9.0
    x[3].mul_(1e-19)
    gold = torch.cat([expected(x, b, 256) for b in w.split(4096)], dim=1)
    # Also exercise several rows in the original layout.
    assert torch.equal(original(x).view(torch.int16), gold.view(torch.int16))
    for h, y in zip(x, gold, strict=True):
        scores = module(h)
        assert torch.equal(scores[0].view(torch.int16), y.view(torch.int16))
        assert torch.equal(
            module.select128(scores), scores.topk(128, dim=1, sorted=False).indices
        )


@pytest.mark.parametrize("m", SIZES)
def test_indices(gpu, m):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        # Intentionally odd BF16 offset. Only the packed weight, activation
        # workspace and mask loads need 16-byte alignment.
        w = torch.zeros((m, 2048), dtype=torch.bfloat16, device="cuda")
        op = gpu.BinaryDraft(w)
        scores = w.new_zeros(m + 1)[1:].view(1, m)
        op.select128(scores)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            result = op.select128(scores)
        for x in cut_cases(m):
            scores.copy_(x)
            gold = cut_reference(x)
            assert torch.equal(
                scores.topk(128, dim=1, sorted=False).indices.cpu(), gold
            )
            assert torch.equal(op.select128(scores).cpu(), gold)
            result.fill_(-1)
            graph.replay()
            assert torch.equal(result.cpu(), gold)
    torch.cuda.current_stream().wait_stream(stream)


def test_invalid(gpu):
    m = SIZES[0]
    w = torch.empty((m, 2048), device="cuda", dtype=torch.bfloat16).zero_()
    x = w.new_empty(1, m)
    for g, f in [(128, True), (256, 1), (256, None)]:
        with pytest.raises(ValueError):
            gpu.BinaryDraft(w, group=g, single_row=f)
    with pytest.raises(ValueError):
        gpu.BinaryDraft(w[:96], single_row=True)
    op = gpu.BinaryDraft(w, single_row=True)
    for value in (
        x.cpu(),
        x.view(-1),
        x.float(),
        x[:, :-1],
        w.new_empty(1, m * 2)[:, ::2],
        x.expand(2, m),
        w.new_empty(1, m, 1),
    ):
        with pytest.raises(ValueError):
            op.select128(value)
    with pytest.raises(ValueError):
        op(w[:2])
    op.single_row = False
    with pytest.raises(ValueError):
        op(w[0])
    op.single_row = True
    op.scales.add_(1.0)
    with pytest.raises(ValueError):
        op.select128(x)
