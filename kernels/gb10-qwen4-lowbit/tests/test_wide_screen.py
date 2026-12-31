"""Wide grouped greedy screening. No checkpoint is needed for these tests."""

import importlib
from types import SimpleNamespace

import pytest
import torch

import batch128_check as bench
import generate


def winner(kernel):
    return importlib.import_module(kernel.__name__ + ".winner")


def test_layout(kernel):
    plan = winner(kernel)._panels
    for size in range(1, 129):
        splits = plan(size)
        assert sum(splits) == size
        assert all(1 <= s <= 8 or s in (16, 32) for s in splits)
        assert sum(s for s in splits if s > 8) == size // 16 * 16
    assert plan(50) == (32, 16, 2)
    assert plan(97) == (32, 32, 32, 1)
    for bad in (False, 0, -8, 1.0, 129):
        with pytest.raises(ValueError):
            plan(bad)


@pytest.mark.parametrize(
    "bad", ["order", "size", "dtype", "device", "stride", "sign", "no_binding"]
)
def test_reject_layout(kernel, bad):
    ref = winner(kernel)
    idx = ref.Index.__new__(ref.Index)
    idx.words = torch.ones(1, dtype=torch.int32)
    idx.order = torch.arange(2048) if bad != "order" else None
    x = torch.zeros(16, 2048, dtype=torch.bfloat16)
    if bad == "size":
        x = x[:15]
    if bad == "dtype":
        x = x.half()
    if bad == "device":
        x = x.to("meta")
    if bad == "stride":
        x = x.T.contiguous().T
    if bad == "sign":
        x = torch._neg_view(x)
    with pytest.raises(ValueError, match="consecutive"):
        idx.filter(x, wide=None if bad == "no_binding" else object())


@pytest.mark.parametrize("n", [16, 32, 64, 65, 97, 128])
def test_replay_alias_and_logit_bypass(kernel, n, monkeypatch):
    b = importlib.import_module(kernel.__name__ + ".batch")
    stream = importlib.import_module(kernel.__name__ + ".stream")
    x = torch.arange(n * 3, dtype=torch.float32).view(n, 1, 3)
    buf = {}
    calls = []

    def select(z):
        calls.append(len(z))
        return buf.setdefault(len(z), torch.empty_like(z)).copy_(z)

    runner = stream.Stream.__new__(stream.Stream)
    runner.head = SimpleNamespace(select=select)
    runner.model = SimpleNamespace(lm_head=object())
    runner._rust_screen = True
    group = b.Batch.__new__(b.Batch)
    group.runner = runner
    group.rust_screen = True
    group.output = x
    group.part_sizes = tuple(s.stop - s.start for s in b._layout(n)[0])
    group.head_sizes = winner(kernel)._panels(n)
    assert torch.equal(group._score(False), x)
    assert calls == list(group.head_sizes)
    calls.clear()
    monkeypatch.setattr(b.target, "_linear", lambda _, z: z + 2)
    assert torch.equal(group._score(True), x + 2)
    assert not calls
    if n <= 64:
        assert torch.equal(runner._screen(x), x)
        assert calls == list(group.head_sizes)


@pytest.mark.parametrize("word", ["estimate", "bound"])
@pytest.mark.parametrize("location", [0, 7, 8, 15, 16, 23, 24, 31])
def test_detect_single_bit(kernel, word, location):
    mod = winner(kernel)
    x = torch.arange(32, dtype=torch.float32).view(-1, 1)

    def compute(z):
        return z + 0.0, z + 3.0

    index = SimpleNamespace(filter=compute)
    pair = compute(x)
    mod._check_filter(index, x, pair)
    # Also covers +0 vs -0 at the first position.
    pair[int(word == "bound")].view(torch.int32)[location, 0] ^= -(2**31)
    with pytest.raises(RuntimeError, match="score or error"):
        mod._check_filter(index, x, pair)


def test_screen_options(kernel):
    for n, bits in [(15, 4), (128, 5), (2, 4), (1, 4), (16, None)]:
        with pytest.raises(ValueError, match="rust-screen"):
            generate.grouped_conditions(
                SimpleNamespace(rust_screen=True, batch_size=n, screen_bits=bits)
            )
    for flag in [True, 1]:
        with pytest.raises(ValueError, match="rust_screen"):
            kernel.load_mtp(None, rust_screen=flag)


@pytest.mark.parametrize("step", range(4))
def test_panel_audit(step):
    panel = [8, 32, 32, 8][step]
    row = {"panel": panel, "wide_projected": 8064 if panel == 32 else 0}
    bench.check_screen(row, 128, False, step)
    for field, old in row.items():
        for value in (True, float(old), old + 1):
            with pytest.raises(ValueError, match="Panel"):
                bench.check_screen({**row, field: value}, 128, False, step)
    for slots, chains in [(64, False), (128, True)]:
        with pytest.raises(ValueError, match="Panel"):
            bench.check_screen(row, slots, chains, step)


def test_projection(gb10, same):
    # Different 16-row tiles, random signs, extreme activations, zeros,
    # and an out-of-domain input whose entire vocabulary must be retained.
    ref = winner(gb10)
    grouped = importlib.import_module(gb10.__name__ + ".grouped_head")
    gain = torch.randn(8192, dtype=torch.bfloat16, device="cuda")
    idx = ref.Index.__new__(ref.Index)
    idx.order = grouped.permutation(gain, gain.device)
    weight = torch.randn(512, 2048, dtype=torch.bfloat16, device="cuda")
    idx.words, idx.scales, idx.norms = [
        t.repeat(485) for t in grouped.pack(weight, idx.order)
    ]
    x = torch.randn(32, 1, 2048, dtype=weight.dtype, device=weight.device)
    x[0].zero_()
    x[7].fill_(2.0**15)
    x[15] *= 1.0e-24
    x[16, 0, 0] = 2.0**34
    x[-1].neg_()
    binding = gb10.front.qualify(x.device)
    assert binding is not None
    for d in (16, 32):
        got = idx.filter(x[:d], wide=binding)
        ref._check_filter(idx, x[:d], got)
        if d == 32:
            assert got[1][16].isposinf().all()
        for sub, a, b in zip(
            x[:d].split(8), got[0].split(8), got[1].split(8), strict=True
        ):
            u, v = idx.filter(sub)
            same(u, a)
            same(v, b)
    idx.scales = idx.scales[:-1]
    with pytest.raises(ValueError, match="storage"):
        idx.filter(x, wide=binding)


def test_reject_bad_panel_coverage():
    import panel_check

    proof = {
        "tied_positions": 9,
        "logits_checked": 256 * bench.ev.V,
        "interval_words": 512 * bench.ev.V,
        "argmax_checks": 512,
        "kept": [1] * 256,
        "estimates": "d" * 64,
        "bounds": "7" * 64,
        "shortlist": "5" * 64,
    }
    valid = {"native": proof, "rounding": proof}
    panel_check.proof(valid, valid)
    for key, value in proof.items():
        bad = value[:-1] if isinstance(value, (list, str)) else value - 1
        with pytest.raises(ValueError):
            panel_check.proof({"native": proof, "rounding": {**proof, key: bad}}, valid)


def test_panel_time_audit():
    import panel_check

    valid = {"triton": [2.0] * 12, "rust": [1.0] * 12}
    row = panel_check.times(valid, "interval", 16)
    assert row["median_ratio"] == 2.0 and row["wins"] == row["pairs"] == 12
    for v in (False, 0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            panel_check.times({**valid, "rust": [1.0] * 11 + [v]}, "interval", 16)
    for n in (11, 13):
        with pytest.raises(ValueError):
            panel_check.times({**valid, "rust": [1.0] * n}, "greedy", 32)


@pytest.mark.parametrize("d", [16, 32])
def test_screen_assembly(d):
    import check_ptx

    src = (
        check_ptx.BASE / check_ptx.LOWBIT / "torch-ext/gb10_qwen4_lowbit/device.ptx"
    ).read_text()
    check_ptx.screen_ptx(src)
    prefix, body = src.split(f".visible .entry screen{d}(", 1)
    with pytest.raises(ValueError, match="arithmetic"):
        check_ptx.screen_ptx(
            prefix
            + f".visible .entry screen{d}("
            + body.replace("mul.rn.f32 ", "mul.rn.f32x2 ", 1)
        )
    valid = (
        f"Function : screen{d}\n"
        + "IMMA.16832.S8.S8 FMUL FADD FMUL FADD FMUL FADD FMUL FADD\n" * (d // 2)
    )
    check_ptx.screen_sass(valid, d)
    for corrupted in (
        "",
        valid.replace("FMUL", "FFMA", 1),
        valid + " FFMA.SAT ",
        valid.replace("IMMA", "HMMA"),
    ):
        with pytest.raises(ValueError, match="rounding"):
            check_ptx.screen_sass(corrupted, d)
