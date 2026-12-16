"""Wide-batch Rust job lists, including a ninth route to one expert."""

import pytest
import torch


@pytest.mark.parametrize("width", [2, 4, 8, 9, 10, 12, 16, 32, 64, 65, 80, 127, 128])
@pytest.mark.parametrize("experts", [8, 16, 256])
def test_jobs(gb10, width, experts):
    api = gb10.front
    labels = torch.rand(width, experts, device="cuda").topk(8, dim=-1).indices
    binding = api.qualify(labels.device)
    assert binding is not None
    packed = api._gather(binding, labels)
    active = {}
    flat = labels.flatten().tolist()
    for i, e in enumerate(flat):
        active.setdefault(e, []).append(i)
    expected = [[-1] * 9 for _ in flat]
    for e, slots in active.items():
        for begin in range(0, len(slots), 8):
            members = slots[begin : begin + 8]
            expected[members[0]][: 1 + len(members)] = [e, *members]
    assert packed.tolist() == expected


def test_reject_synthetic_routes(gb10):
    labels = torch.arange(8, device="cuda").repeat(16, 1)
    binding = gb10.front.qualify(labels.device)
    assert binding is not None
    for bad in [
        labels[:1],
        labels.repeat(9, 1)[:129],
        labels[:, :7].contiguous(),
        labels.int(),
        labels.cpu(),
        labels[::2],
    ]:
        with pytest.raises(ValueError):
            gb10.front._gather(binding, bad)


@pytest.mark.parametrize("bits", [3, 4, 12])
@pytest.mark.parametrize("width", [10, 12, 16])
def test_higher_fan_in(gb10, bits, width, same):
    api = gb10.front
    ops = gb10.kernels
    labels = torch.rand(width, 16, device="cuda").topk(8, dim=-1).indices
    # Two jobs for each selected expert. Check down-projection scatter,
    # where inputs differ for every request/expert pair.
    labels[1:] = labels[0].clone()
    binding = api.qualify(labels.device)
    mapped = api._gather(binding, labels)
    v = width // 2
    for m, k in ((1024, 2048), (2048, 512)):
        raw = torch.randn(16, m, k, device="cuda", dtype=torch.bfloat16)
        if bits == 12:
            w = ops.lossless.encode(raw)
            fmt = ops.loss_frag
        else:
            w = gb10.pack(raw, bits, group=128, compact=True)
            fmt = ops.fragments
        fmt.transform(w)
        x = torch.randn(
            width if k == 2048 else width * 8, k, device="cuda", dtype=raw.dtype
        )
        want = []
        for a, b in zip(x.chunk(2), labels.chunk(2), strict=True):
            assert b.size(0) == v
            want.append(fmt.project(a, w, b, mapped=ops.fragments.coalesce(b)))
        same(fmt.project(x, w, labels, mapped=mapped), torch.cat(want))
