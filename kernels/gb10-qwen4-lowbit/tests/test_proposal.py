"""Check the proposal-only integer search before reranking or target verification."""

from types import SimpleNamespace

import pytest
import torch


def random(*shape):
    return torch.randn(shape, device="cuda", dtype=torch.bfloat16)


def unpack(w):
    # Undo all four registers independently of the packer.
    i = torch.arange(4, device=w.words.device, dtype=torch.int32)
    shift = i[:, None] * 2 + 8 * i
    q = w.words.view(-1, 64, 8, 4, 1, 1) >> shift
    y = (q & 3).view(-1, 64, 8, 4, 2, 2, 4)
    t = y.permute(0, 5, 2, 1, 4, 3, 6).reshape(-1, 2048)
    return 2 * t - 3


def test_integer_vocabulary(gb10, same):
    api = gb10.draft.rough
    weight = random(512, 2048)
    weight[3] = 0
    weight[11::127, 2::64] *= 40
    w = api.Rough(weight)
    assert w.nbytes == weight.numel() // 4 + 2 * weight.numel() // w.group
    q = unpack(w).float().view(w.m, -1, w.group)
    v = w.scales.transpose(1, 2).reshape(w.m, -1).float()
    # The reconstruction follows the fixed codebook including zero scales.
    ref = weight.float().view(w.m, -1, w.group)
    scale = (ref.square().mean(-1).sqrt() * 0.5).clamp_min(1e-12)
    for _ in range(4):
        magnitudes = torch.where(ref.abs() >= 2 * scale[..., None], 3.0, 1.0)
        scale = (
            (ref.abs() * magnitudes).sum(-1) / magnitudes.square().sum(-1)
        ).clamp_min(1e-12)
    magnitude = torch.where(ref.abs() >= 2 * scale[..., None], 3.0, 1.0)
    # Every scale and decision above is a proposal heuristic. Check
    # algebraic values and encoded register locations separately.
    same(q, torch.where(ref >= 0, magnitude, -magnitude))
    same(v.half(), scale.half())
    for d in range(1, 8):
        x = random(d, 2048)
        if d > 2:
            x[1].zero_()
            x[2, ::17] *= -16
        i, sx, off = w.inputs(x)
        assert i.dtype == torch.int8
        assert torch.equal(off, 3 * i.int().view(d, -1, w.group).sum(2))
        terms = (q.unsqueeze(0) * i.view(d, 1, -1, w.group).float()).sum(-1)
        acc = torch.zeros((d, w.m), device=q.device)
        for j in range(2048 // w.group):
            acc += terms[:, :, j] * (sx[:, j, None] * v[:, j])
        same(w.project(x), acc.bfloat16())


@pytest.mark.parametrize("bits", [4, 8, 12])
def test_retrieved_rows(gb10, same, bits):
    api = gb10.draft.shortlist
    weight = random(2, 2560, 2048)
    if bits == 12:
        p = gb10.lossless.encode(weight)
    elif bits == 8:
        p = gb10.dense.symmetric.pack(weight)
    else:
        p = gb10.pack(weight, bits, group=32)
    gb10.lanes.transform(p)
    full = p.reference().flatten(0, 1)
    runner = SimpleNamespace(model=SimpleNamespace(lm_head=SimpleNamespace(packed=p)))
    for n in (1, 3, 7):
        # With one nonzero there is no ambiguity from FP32 reductions.
        x = torch.zeros(n, 2048, dtype=full.dtype, device=full.device)
        idx = torch.arange(n, device=x.device)
        columns = (idx * 421 + 127) % 2048
        x[idx, columns] = 1
        ids = torch.randint(0, 5120, (n, 128), device=x.device)
        same(api.rescore(x, p, ids), full[ids, columns[:, None]])
        scores = random(n, 5120)
        scores[:, 0] = -torch.inf
        if n == 1:
            result = api.select(runner, x, scores, 1)
            assert result.shape == (n, 1) and (result != 0).all()
        else:
            values, ids = api.select(runner, x, scores, 16)
            assert (ids != 0).all()
            same(values, full[ids, columns[:, None]])
