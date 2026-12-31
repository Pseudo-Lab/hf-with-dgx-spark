"""Test the microscale payload, solver, and multi-route BF16 projection."""

from importlib import import_module

import pytest
import torch

import check_ptx
import micro_reference as independent


@pytest.mark.parametrize(
    "name,count", [("p4_up", 5), ("p4_down", 5), ("p4_encode", 3), ("p4_lookup", 3)]
)
def test_control(name, count):
    args = [f".param .u64 .ptr .align 1 {name}_param_{i}" for i in range(count)]
    args.append(f".param .u64 {name}_param_{count}")
    src = (
        ".version 9.0\n.target sm_121\n.address_size 64\n"
        + f".visible .entry {name}({', '.join(args)}) {{ret;}}\n"
    )
    assert check_ptx.signatures(src) == {name: count + 1}
    with pytest.raises(ValueError):
        check_ptx.signatures(
            src.replace(args[-1], f".param .u64 .ptr .align 1 {name}_param_{count}")
        )


def test_metadata(kernel):
    cache = import_module(kernel.__name__ + ".cache")
    plan = [[4, 4]] * 40
    spec = {
        "plan": plan,
        "group": 32,
        "compact": True,
        "ple_bits": 3,
        "dense": "hybrid",
    }
    cache._check_micro(spec, plan)
    for update in (
        {"group": 128},
        {"group": 32.0},
        {"compact": 1},
        {"ple_bits": 2},
        {"sign_code": "h16"},
        {"dense": "extended"},
    ):
        with pytest.raises(ValueError):
            cache._check_micro(spec | update, plan)
    with pytest.raises(ValueError):
        cache._check_micro(spec, [[4, 3]] * 40)
    for shape in (
        (0, 1024, 2048),
        (257, 1024, 2048),
        (1, 2048, 2048),
        (True, 2048, 512),
    ):
        with pytest.raises(ValueError):
            kernel.microscale.Expert(shape, "cpu")


def test_parity(kernel, same):
    mod = kernel.microscale
    grid, book = mod.tables(torch.device("cpu"))
    assert grid.nbytes == book.nbytes == 256
    same(
        book.view(torch.uint8)
        .transpose(1, 2)
        .contiguous()
        .view(torch.bfloat16)
        .view(16, 8),
        grid,
    )
    w = mod.Expert((1, 2048, 512), "cpu")
    assert 2 * w.nbytes == 2048 * 512
    w.low.zero_()
    for index in range(16):
        for lane in range(4):
            # First word in the row starts in lane zero. Set a single
            # magnitude bit to encode the desired parity per lane.
            w.low[0, 0, index // 2, lane, (index % 2) * 2] = (index >> lane) & 1
    vals = w.reference()[0, 0].view(16, 32)
    for index in range(16):
        for col in range(32):
            mag = (index >> (col // 2)) & 1 if col < 8 and col % 2 == 0 else 0
            assert vals[index, col] == grid[index, mag]
    w.low.zero_()
    for i in range(8):
        bit = 3 + 4 * (i // 2) + 16 * (i % 2)
        w.low[0, 0, i, 0, 0] = -(1 << 31) if bit == 31 else (1 << bit)
    row = w.reference()[0, 0]
    for i in range(8):
        at = i * 64 + 8 * (i // 2) + i % 2
        assert row[at] == -grid[1, 0]
    assert int((row < 0).sum()) == 8


def test_encoder_cpu():
    x = torch.zeros((1, 16, 64), dtype=torch.bfloat16)
    assert not independent.cpu_encoder(x).any()
    x[0, 0, 0] = torch.nan
    with pytest.raises(ValueError):
        independent.cpu_encoder(x)
    pattern = torch.tensor(
        [
            0,
            0.25,
            0.75,
            1.25,
            1.75,
            2.5,
            3.5,
            5.0,
            6.0,
            7.0,
            -7.0,
            -5.0,
            0.25,
            0.75,
            1.0,
            -1.0,
        ]
    )
    a = pattern.repeat(2)
    assert independent.mxfp4(a, False)[:12].tolist() == [
        0,
        0,
        1,
        1,
        2,
        2,
        4,
        4,
        6,
        6,
        -6,
        -4,
    ]
    assert independent.mxfp4(a, True)[8:12].tolist() == [6, 8, -8, -4]


@pytest.mark.parametrize("m,k", [(1024, 2048), (2048, 512)])
def test_solver(gb10, same, m, k):
    mod = gb10.microscale
    dev = torch.device("cuda", torch.cuda.current_device())
    src = (torch.randn((1, m, k), dtype=torch.float32, device=dev) * 0.021).bfloat16()
    src[0, 0].zero_()
    src[0, 1].fill_(-0.0)
    src[0, 2] = (torch.arange(k, device=dev) % 128) / 2048
    src[0, 3] = torch.arange(k, device=dev) % 2 * 16 - 8
    expected = independent.cpu_encoder(src[:, :64].cpu())
    w = mod.pack(src)
    same(expected, w.low[:, :4].cpu())
    same(mod.pack(src, lookup=False).low, w.low)
    same(mod.pack(src).low, w.low)
    same(gb10.kernels.unpack(w), w.reference())
    src[0, 0, 0] = torch.inf
    with pytest.raises(ValueError):
        mod.pack(src)
    with pytest.raises(ValueError):
        mod.pack(torch.randn(1, 16, 512, device=dev))


@pytest.mark.parametrize("m,k", [(1024, 2048), (2048, 512)])
def test_routing(gb10, same, m, k):
    dev = torch.device("cuda", torch.cuda.current_device())
    mod = gb10.microscale
    w = mod.Expert((16, m, k), dev)
    w.low.random_(-(1 << 31), 1 << 31)
    raw = w.reference()
    same(gb10.kernels.unpack(w), raw)
    same(mod.audit_weights(w), raw)
    idx = torch.tensor([-1, 3, 2**33], device=dev)
    got = gb10.kernels.unpack(w, idx)
    same(got[1], raw[3])
    assert not got[[0, 2]].view(torch.int16).any()
    binding = mod.front.qualify(dev)
    for n in (1, 2, 3, 7, 8, 16):
        labels = torch.rand(n, 16, device=dev).argsort(1)[:, :8].contiguous()
        x = torch.randn(
            (n if k == 2048 else n * 8, k), device=dev, dtype=torch.bfloat16
        )
        vec = x.repeat_interleave(8, 0) if k == 2048 else x
        y = torch.cat(
            [
                torch.bmm(raw[ids], v[:, :, None]).squeeze(2)
                for ids, v in zip(labels, vec.split(8), strict=True)
            ]
        )
        w.fragment_words = False
        same(gb10.kernels.project(x, w, labels), y)
        if n >= 3:
            same(gb10.kernels.project(x, w, labels, labels.flatten().sort()), y)
        w.fragment_words = True
        same(mod.project(x, w, labels), y)
        same(gb10.kernels.project(x, w, labels), y)
        if n > 1:
            jobs = mod.front._gather(binding, labels)
            same(mod.project(x, w, labels, jobs), y)
        else:
            bad = labels.clone()
            bad[0, :4] = torch.tensor([-1, 16, 1 << 32, -(1 << 63)], device=dev)
            out = mod.project(x, w, bad)
            same(out[4:], y[4:])
            assert not out[:4].view(torch.int16).any()
            with pytest.raises(ValueError):
                mod.project(x, w, bad.int())
            with pytest.raises(ValueError):
                mod.project(x, w, bad, bad)
    counts = torch.tensor(
        [0, 1, 2, 5, 8, 13, 16, 17, 21, 32, 33, 64, 65, 127, 128, 150], device=dev
    )
    ordered = torch.repeat_interleave(torch.arange(len(counts), device=dev), counts)
    _, plan = gb10.kernels.schedule(ordered)
    x = torch.randn(len(ordered), k, device=dev, dtype=torch.bfloat16)
    same(
        gb10.kernels.grouped(x, w, plan),
        torch.nn.functional.grouped_mm(
            x, raw.transpose(1, 2), offs=plan[0][: len(raw)]
        ),
    )


@pytest.mark.parametrize("m,k", [(1024, 2048), (2048, 512)])
def test_dictionary(gb10, same, m, k):
    # All finite signed BF16 encodings in [-8,8], including subnormals
    # and negative zero. Permute into different parity groups as well.
    dev = torch.device("cuda", torch.cuda.current_device())
    gen = torch.Generator(device=dev).manual_seed(1678141)
    mag = torch.arange(0x4101, device=dev, dtype=torch.int32)
    words = torch.cat((mag, mag | 0x8000)).to(torch.int16)
    flat = words.repeat((m * k + words.numel() - 1) // words.numel())[: m * k]
    for values in (flat, flat[torch.randperm(m * k, generator=gen, device=dev)]):
        x = values.view(torch.bfloat16).view(1, m, k)
        same(gb10.microscale.pack(x, lookup=False).low, gb10.microscale.pack(x).low)
    with pytest.raises(ValueError, match="boolean"):
        gb10.microscale.pack(x, lookup=1)
    x[0, 0, 0] = 8.0625
    with pytest.raises(ValueError, match="finite"):
        gb10.microscale.pack(x)
