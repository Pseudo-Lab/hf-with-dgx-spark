"""Protect both measured objectives when proposing new H16 settings."""

import pytest
import torch


@pytest.mark.parametrize("second", [0, 1])
def test_all_2048_sign_candidates(kernel, second):
    p = kernel.polish
    rng = torch.Generator().manual_seed(918)
    n = 16
    mode = torch.arange(16, dtype=torch.int32)
    signs, mask, h, book = p._tables(torch.device("cpu"))
    lookup = signs[torch.randint(2048, (n, 4, 2), generator=rng)].view(n, 4, 32)
    diag = mask[:, None]
    s = torch.where(mode % 2 == 0, 1.0, -1.0)
    units = torch.ones(n)
    g = torch.ones_like(mode)
    x = torch.randint(-16, 17, (n, 4, 32), generator=rng).float()
    w = torch.ones_like(x)
    v = torch.zeros_like(x)
    coeff = p._coefficients(x, w, v, w, s, g, units, lookup, diag, h, mode, second)
    predicted = coeff @ book.float()
    # Score every legal code by directly transforming each sign vector
    # in the selected half. Includes the identity and all 15 masks.
    basis = kernel.polish.refine._bases(torch.device("cpu"))
    for i, r in enumerate(basis):
        z = lookup[i, 0].repeat(2048, 1)
        z[:, 16 * second : 16 * second + 16] = signs
        error = (z @ r.T - x[i, 0]).square().sum(1)
        # Differences remove the constant term.
        assert torch.equal(error - error[0], predicted[i, 0] - predicted[i, 0, 0])


def test_both_or_neither(kernel):
    x = torch.zeros((6, 4, 32))
    p = torch.ones_like(x)
    p[:, :, 0] = 8
    old = torch.ones_like(x)
    new = old.clone()
    new[0, :, 0] = 0
    new[1, :, 0] = 0
    new[1, :, 1] = 4
    new[2, :, 0] = 1.9
    new[2, :, 1:] = 0
    new[4, :, 1] = float("nan")
    new[5, :, 1] = float("inf")
    assert kernel.polish._accept(x, p, old, new).tolist() == [
        True,
        False,
        False,
        False,
        False,
        False,
    ]


def synthetic(api, dev):
    mod = api.polish
    size = (2, 16, 512)
    r = torch.Generator(device=dev).manual_seed(34201)
    raw = api.trellis.Expert(size, 3, 128, dev, cyclic=True)
    raw.low.random_(-32768, 32768, generator=r)
    raw.high.random_(-32768, 32768, generator=r)
    raw.scale.fill_(0.5)
    raw.scale[:, ::2].neg_()
    raw.column.fill_(0.125)
    z = mod.parity.Coded.empty(raw, "h16")
    z.code.random_(-(2**31), 2**31, generator=r)
    x = z.reference().float()
    x = (x * 0.97 + torch.randn(x.shape, device=dev, generator=r) * 0.004).bfloat16()
    return x, torch.rand((2, 512), device=dev, generator=r), z


def compare(api, dev):
    x, p, src = synthetic(api, dev)
    original = {k: t.clone() for k, t in src.named_buffers()}
    a = api.polish_h16(x, p, src, search=False)
    b = api.polish_h16(x, p, src)
    repeat = api.polish_h16(x, p, src)
    assert all(torch.equal(original[k], v) for k, v in src.named_buffers())
    for key, t in b.named_buffers():
        same = dict(repeat.named_buffers())[key]
        assert torch.equal(t.view(torch.uint8), same.view(torch.uint8))
        if key not in ("base.scale", "code"):
            assert torch.equal(original[key], t)
    assert all(z.nbytes == src.nbytes for z in (a, b))
    assert torch.equal(original["code"][..., :2], a.code[..., :2])
    assert torch.equal(
        original["code"][..., 2] & 0x0FFFFFFF, a.code[..., 2] & 0x0FFFFFFF
    )
    assert torch.equal(
        (original["code"][..., 2] >> 24) & 15, (b.code[..., 2] >> 24) & 15
    )
    for before, after in ((src, a), (a, b)):
        y = before.reference()
        z = after.reference()
        accepted = api.polish._accept(x, p[:, None].expand_as(x), y, z)
        equal = (y.view(torch.int16) == z.view(torch.int16)).view(-1, 128).all(1)
        assert (accepted | equal).all() and accepted.any()
        if x.is_cuda:
            assert torch.equal(after.restore().view(torch.int16), z.view(torch.int16))
            assert torch.equal(
                api.kernels.unpack(after).view(torch.int16), z.view(torch.int16)
            )


def test_cpu_weight_only(kernel):
    compare(kernel, torch.device("cpu"))


def test_gpu_weight_only(gb10):
    compare(gb10, torch.device("cuda", torch.cuda.current_device()))


def test_gpu_sign_choices(gb10):
    import importlib

    gpu = importlib.import_module(gb10.__name__ + ".polish_gpu")
    dev = torch.device("cuda", torch.cuda.current_device())
    _, _, _, book = gb10.polish._tables(dev)
    # Integer dot products fit exactly in the accumulator. Ties use
    # the first index in each stripe and then the earliest stripe.
    a = torch.randint(-8, 9, (64, 32), device=dev).float()
    a[0].zero_()
    winner = gpu.match(a, book)
    want = (a.float() @ book.float()).argmin(1)
    assert torch.equal(winner, want)
    assert int(winner[0]) == 0
    with pytest.raises(ValueError):
        gpu.match(a[1:], book)


def test_validation_and_no_improving_move(kernel):
    x, p, z = synthetic(kernel, torch.device("cpu"))
    x = z.reference()
    out = kernel.polish_h16(x, p, z)
    for key, t in out.named_buffers():
        assert torch.equal(
            t.view(torch.uint8), dict(z.named_buffers())[key].view(torch.uint8)
        )
    with pytest.raises(ValueError):
        kernel.polish_h16(x, p, z, search=1)
    with pytest.raises(ValueError):
        kernel.polish_h16(x.float(), p, z)
    with pytest.raises(ValueError):
        kernel.polish_h16(x, p.half(), z)
    with pytest.raises(ValueError):
        kernel.polish_h16(x, p, z.base)
    with pytest.raises(ValueError):
        kernel.polish_h16(x, p * float("nan"), z)
    with pytest.raises(ValueError):
        kernel.polish_h16(x, p, object())
    z.fragment_words = True
    with pytest.raises(ValueError):
        kernel.polish_h16(x, p, z)


def test_offline_proof_of_both_costs():
    import h16_polish_check as audit

    x = {
        "buffers": {"code": "a", "base.scale": "b"},
        "decoded": "old",
        "sse": 1.0,
        "weighted_sse": 2.0,
    }
    y = {
        "buffers": {"code": "c", "base.scale": "d"},
        "decoded": "new",
        "sse": 0.8,
        "weighted_sse": 1.8,
    }
    counts = {
        "panels": 8,
        "improved": 3,
        "plain_improved": 2,
        "changed": 120,
        "scale": 3,
        "gain": 1,
        "signs": 0,
    }
    audit.pair(x, y, counts, 8, True)
    for key, bad in (
        ("scale", 4),
        ("gain", 0),
        ("signs", 1),
        ("improved", 0),
        ("changed", 385),
        ("plain_improved", 0),
    ):
        with pytest.raises(ValueError):
            audit.pair(x, y, {**counts, key: bad}, 8, True)
    for key, bad in (("weighted_sse", 2.001), ("sse", 1.001), ("decoded", "old")):
        with pytest.raises(ValueError):
            audit.pair(x, {**y, key: bad}, counts, 8, True)
