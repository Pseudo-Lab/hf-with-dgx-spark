"""One-copy K layout, exceptional rows and live CUDA graph positions."""

from types import SimpleNamespace

import pytest
import torch


def test_permutation(kernel, same):
    # Every BF16 bit pattern, including NaN payloads. The prompt may be a
    # transposed view with non-unit stride in the sequence dimension.
    seq = torch.arange(65536, dtype=torch.int32).short().view(torch.bfloat16)
    k = seq.view(1, 128, 2, 256).transpose(1, 2)
    buf = kernel.bounded.Prefix("cpu", 4096, striped=True)
    buf.keys.fill_(-0.0)
    kernel.watch._write(buf.keys[:, :, :128], k)
    same(buf.read_keys(128), k)
    for lane in range(4):
        x = buf.keys[:, :, :128].view(1, 2, 128, 8, 4, 8)[..., lane, :]
        y = k.view(1, 2, 128, 8, 4, 4, 2)[..., lane, :].flatten(-2)
        same(x, y)
    same(buf.keys[:, :, 128:], torch.full_like(buf.keys[:, :, 128:], -0.0))
    with pytest.raises(ValueError, match="Striped keys"):
        kernel.bounded.Prefix("cpu", 2048, striped=True)
    with pytest.raises(ValueError, match="Striped keys"):
        kernel.bounded.Prefix("cpu", 4096, striped=1)


@pytest.mark.parametrize("d", [1, 2, 3, 4, 5, 6, 7, 8, 16])
@torch.inference_mode()
def test_insert(kernel, gb10, same, d):
    cap = 16384 if d in (8, 16) else 4096
    bf = {"dtype": torch.bfloat16, "device": "cuda"}
    a = kernel.bounded.Prefix("cuda", cap, striped=True)
    b = kernel.bounded.Prefix("cuda", cap)
    k = torch.randn(d, 1, 2, 256, **bf)
    kv = torch.randn(d, 1024, **bf)
    v = kv.view(d, 2, 2, 256)[:, 1]
    pos = torch.arange(d, device=k.device)
    large = 2**32
    data = torch.randn(1, cap, 2, 256, **bf).transpose(1, 2)
    layer = SimpleNamespace(
        keys=data,
        values=data.clone(),
        compressed_states={"indexer": torch.zeros(1, cap // 4, 128, **bf)},
        compression_tails={"indexer": torch.zeros(1, 4, 256, **bf)},
    )
    data[0, 1, 127, 9] = float("inf")
    data[0, 1, 129, 13] = -0.0
    a.reset(layer)
    b.reset(layer)
    same(a.read_keys(cap), data)
    same(a.unsafe, b.unsafe)

    def new():
        kernel.watch._insert(k, v, pos, a.keys, a.values, a.unsafe)

    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        new()
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=side):
        new()
    a.reset(layer)
    for start, extreme in zip(
        (cap - d, 126, 2045, 2045, 126, 0),
        (float("nan"), -float("inf"), large * 2, -large, 0.0, -0.0),
        strict=True,
    ):
        pos.copy_(start + torch.arange(d, device=k.device))
        k.normal_()
        kv.normal_()
        k[-1, 0, 1, 39] = extreme
        v[0, 0, 241] = extreme
        graph.replay()
        b.keys.index_copy_(2, pos, k.transpose(0, 1).transpose(1, 2))
        b.values.index_copy_(2, pos, v.transpose(0, 1)[None])
        kernel.watch.mark(b.keys, b.values, b.unsafe, pos, d)
        same(a.read_keys(cap), b.keys)
        same(a.values, b.values)
        same(a.unsafe, b.unsafe)
