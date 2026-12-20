"""Host contract, integer payloads, holes between heads and all rollback lengths."""

import importlib
from types import SimpleNamespace

import check_ptx
import pytest
import torch


def mod(api):
    return importlib.import_module(api.__name__ + ".preflight_bits")


def test_descriptor_abi():
    tag = "preflight_bits"
    p = [f".param .u64 .ptr .align 1 {tag}_param_{i}" for i in range(5)]
    p.append(".param .u64 preflight_bits_param_5")
    header = ".version 9.0\n.target sm_121\n.address_size 64\n"
    src = header + f".visible .entry {tag}({', '.join(p)}) {{ret;}}\n"
    assert check_ptx.signatures(src) == {tag: 6}
    with pytest.raises(ValueError, match="integer control"):
        check_ptx.signatures(
            src.replace(p[-1], p[-1].replace(".u64 ", ".u64 .ptr .align 1 "))
        )


def test_layout(kernel):
    bits = mod(kernel)
    x = torch.zeros(8, 16)
    assert bits._words(x, x.device) == 64
    for buf in (
        x[:0],
        x.t(),
        x[1, :3],
        x[0, 1:3],
        x.double(),
        x.to(torch.int32),
        x.to(torch.uint8),
    ):
        with pytest.raises(ValueError):
            bits._words(buf, x.device)
    with pytest.raises(ValueError):
        list(bits._slices("keys", x, x[:1]))
    with pytest.raises(ValueError):
        list(bits._slices("state", x.t(), x.t()))
    with pytest.raises(ValueError):
        bits._Prefix(SimpleNamespace(device=x.device), None)
    with pytest.raises(ValueError), kernel.front.reuse_preflight(device=True):
        pass
    with pytest.raises(ValueError), kernel.front.reuse_preflight(shared=True, device=1):
        pass
    with kernel.front.reuse_preflight(shared=True, device=True):
        with kernel.front.reuse_preflight():
            assert not kernel.front._DEVICE_PREFLIGHT.get()
        assert kernel.front._DEVICE_PREFLIGHT.get()
    assert not kernel.front._DEVICE_PREFLIGHT.get()


@pytest.mark.parametrize(
    "words", [1, 255, 256, 257, 1023, 1024, 1025, 2048, 2049, 262144]
)
def test_compare_words(gb10, words):
    bits = mod(gb10)
    a = torch.zeros(2 * words, device="cuda")
    a.view(torch.int32)[0] = 0x7FC00001  # NaN payload
    expected = a.clone()
    kv = torch.zeros(1, 2, 32768, 256, device=a.device, dtype=torch.bfloat16)
    states = [
        ("length", torch.tensor([-1234], device=a.device)),
        ("keys", kv[:, :, :275]),
        ("recurrent", a.clone()),
        ("groups", torch.zeros(1, 69, 128, device=a.device, dtype=torch.bfloat16)),
        ("conv", torch.zeros(1, 8192, 4, device=a.device, dtype=torch.bfloat16)),
        ("tail", torch.zeros(1024, device=a.device, dtype=torch.bfloat16)),
    ]
    runner = SimpleNamespace(
        device=a.device,
        length=275,
        position=torch.tensor([275], device=a.device),
        _views=lambda _: [(k, v, None) for k, v in states],
    )
    proof = bits._Prefix(runner, None)

    def check():
        proof.check(runner, None, a, expected)

    kv[:, :, 275:] = 42  # unused capacity must be invisible
    check()
    for tensor in (
        states[0][1],
        kv[0, 0, 274],
        kv[0, 1, 274],
        states[2][1],
        states[3][1],
        states[4][1],
        states[5][1],
    ):
        y = tensor.view(torch.uint8).view(-1)
        for i in (0, -1):
            y[i].bitwise_xor_(128)
            with pytest.raises(RuntimeError, match="bits 4"):
                check()
            y[i].bitwise_xor_(128)
    check()
    a.view(torch.int32)[0].bitwise_xor_(1)
    with pytest.raises(RuntimeError, match="bits 2"):
        check()
    a.copy_(expected)
    a[-1] = -0.0
    with pytest.raises(RuntimeError, match="bits 2"):
        check()
    runner.position.add_(1)
    with pytest.raises(RuntimeError, match="bits 3"):
        check()
    a.copy_(expected)
    with pytest.raises(RuntimeError, match="bits 1"):
        check()
    runner.position.sub_(1)
    check()
    with pytest.raises(ValueError):
        proof.check(runner, None, a.to(torch.bfloat16), expected)
    with (
        torch.cuda.stream(torch.cuda.Stream()),
        pytest.raises(RuntimeError, match="binding"),
    ):
        check()
    native = torch.zeros(4 * words, device=a.device, dtype=torch.bfloat16)
    scores = native.clone()
    proof.check(runner, None, native, scores)
    native[-1] = -0.0
    with pytest.raises(RuntimeError, match="bits 2"):
        proof.check(runner, None, native, scores)
    with pytest.raises(ValueError):
        proof.check(runner, None, scores.long(), scores.long())
    states[2] = ("recurrent", states[2][1].clone())
    with pytest.raises(RuntimeError, match="binding"):
        check()


@pytest.mark.parametrize(
    "width,fault,at",
    [(64, i, 31) for i in (0, 1, 2, 4, 7)]
    + [(512, 0, 512), (512, 7, 512), (1024, 0, 1024), (1024, 7, 1024)],
)
@pytest.mark.parametrize("combine", [False, True])
def test_device_rollback(gb10, width, fault, at, combine):
    preflight = importlib.import_module(gb10.__name__ + ".preflight")

    class State:
        def __init__(self):
            self.length = 0
            self.position = torch.zeros(1, device="cuda", dtype=torch.int64)
            self.device = self.position.device
            self.head = None
            self.prefixes = {}
            self.live = torch.zeros(8, device=self.device)
            self.steps = []

        def _prefill(self, ids):
            return SimpleNamespace(cache=ids)

        def _views(self, cache):
            yield "state", self.live, None

        def _load(self, cache, n):
            self.length = n
            self.position.fill_(n)
            self.live.zero_()

        def _step(self, token):
            self.steps.append(self.length - 18)
            self.length += 1
            self.position.add_(1)
            self.live.add_(1)
            return self.live.reshape(1, 1, 8)

    class Block:
        def __init__(self, width, bits):
            self.width = width
            self.scores = (
                torch.arange(1, width + 1, device="cuda", dtype=torch.float32)
                .reshape(-1, 1, 1)
                .repeat(1, 1, 8)
            )
            self.bits = bits

        def verify(self, now, tokens):
            return self.scores

        def commit(self, state, n):
            assert state.length == 19 and state.live[0].item() == 0
            state.length += n
            state.live.fill_(n)
            state.position.add_(n)
            if n == at:
                if self.bits & 1:
                    state.position.sub_(1)
                if self.bits & 2:
                    self.scores[0].view(torch.int32).bitwise_xor_(1)
                if self.bits & 4:
                    state.live.view(torch.int32).bitwise_xor_(1)

    state = State()
    with gb10.front.reuse_preflight(shared=True, device=True, fast=combine) as trace:
        if combine and at == 31:
            # Faults from an earlier graph must survive a matching tail.
            blocks = [Block(32, fault), Block(width, 0)]
            if fault == 7:
                blocks = [Block(32, b) for b in (1, 2, 4, 0)]
        else:
            blocks = [Block(32, 0), Block(width, fault)]
        if fault:
            with pytest.raises(RuntimeError, match=f"bits {fault} "):
                preflight.shared(state, blocks, trace)
            assert not trace and state.steps == list(range(1, at + 1))
        else:
            preflight.shared(state, blocks, trace)
            assert [x["commits"] for x in trace] == [32, width] and state.steps == list(
                range(1, width + 1)
            )


@pytest.mark.parametrize("width", [512, 1024])
def test_vocab_table(gb10, width):
    # One maximal BF16 table. Perturb the last live word in the last row and
    # the second KV head. The stride gap in the first head must be ignored.
    bits = mod(gb10)
    n = 19 + width
    expected = torch.zeros((width, 1, 248320), device="cuda", dtype=torch.bfloat16)
    scores = expected.clone()
    keys = torch.zeros((1, 2, 32768, 256), device=expected.device, dtype=torch.bfloat16)
    now = SimpleNamespace(
        device=expected.device,
        length=n,
        position=torch.tensor([n], device=expected.device),
        _views=lambda _: [("keys", keys[:, :, :n], None)],
    )
    verify = bits._Prefix(now, None)
    keys[:, :, n:] = -0.0
    verify.check(now, None, scores, expected)
    scores[-1, 0, -1] = -0.0
    with pytest.raises(RuntimeError, match="bits 2 "):
        verify.check(now, None, scores, expected)
    now.position.add_(1)
    keys[0, 1, n - 1, -1] = -0.0
    with pytest.raises(RuntimeError, match="bits 7 "):
        verify.check(now, None, scores, expected)


def test_fast_preflight(kernel):
    target = importlib.import_module(kernel.__name__ + ".target")
    for options in (
        {"fast": True},
        {"fast": True, "shared": True},
        {"fast": 1, "shared": True, "device": True},
    ):
        with pytest.raises(ValueError), kernel.front.reuse_preflight(**options):
            pass
    direct = SimpleNamespace(_direct=True)
    standard = SimpleNamespace(_direct=False)
    assert target._capture_passes(direct) == 3
    with kernel.front.reuse_preflight(shared=True, device=True, fast=True):
        assert target._capture_passes(direct) == 2
        assert target._capture_passes(standard) == 3
        with kernel.front.reuse_preflight():
            assert target._capture_passes(direct) == 3
        assert target._capture_passes(direct) == 2
    assert target._capture_passes(direct) == 3
