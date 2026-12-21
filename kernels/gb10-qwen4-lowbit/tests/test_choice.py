"""Greedy row ordering and graph ownership. Run in the pinned GB10 runtime."""

from importlib import import_module

import pytest
import torch

import generate


def mod(kernel):
    return import_module(kernel.__name__ + ".choice")


def test_reject_storage_without_loading_a_device(kernel):
    pick = mod(kernel)
    for bad in (
        None,
        0,
        torch.zeros(3, 1, 248320, dtype=torch.bfloat16),
        torch.empty((1, 1, 248320), device="meta"),
    ):
        with pytest.raises(ValueError):
            pick.select(bad)


def test_cli_policy(monkeypatch, capsys):
    class Parsed(Exception):
        pass

    def inspect(args):
        raise Parsed(vars(args))

    def run(*flags):
        monkeypatch.setattr(
            generate.sys, "argv", ["generate.py", "local", *flags, "Text"]
        )
        generate.main()

    monkeypatch.setattr(generate, "grouped_conditions", inspect)
    for flags in (
        ("--spark-1024", "w3"),
        ("--spark-1024", "bf16"),
        ("--profile", "channel4", "--rust-int8-mtp7", "--capacity", "32768"),
    ):
        with pytest.raises(Parsed) as plain:
            run(*flags)
        with pytest.raises(Parsed) as after:
            run(*flags, "--rust-choice")
        assert not plain.value.args[0]["rust_choice"]
        assert after.value.args[0] == {**plain.value.args[0], "rust_choice": True}
    for more in [
        [],
        ["--profile", "lossless-plus", "--rust-mtp7", "--capacity", "32768"],
    ]:
        with pytest.raises(SystemExit) as error:
            run(*more, "--rust-choice")
        assert error.value.code == 2 and "--rust-choice" in capsys.readouterr().err


def test_fixed_and_replay_skip_choice(kernel):
    stream = import_module(kernel.__name__ + ".stream").Stream
    runner = stream.__new__(stream)

    class Reject:
        def lookup(self, x):
            raise AssertionError("Unmasked path used")

    runner._rust_choice = Reject()
    runner.eos = torch.tensor([0])
    values = torch.tensor([[[6, 4, 1]]], dtype=torch.bfloat16)
    assert runner._pick(values, True, None).item() == 1
    assert runner._pick(values, False, torch.tensor([2])).item() == 2


@pytest.mark.parametrize(
    "rows", (1, 2, 3, 4, 5, 6, 7, 8, 16, 32, 64, 128, 256, 512, 1024)
)
def test_full_range(gb10, rows):
    pick = mod(gb10)
    # Integer patterns exercise signaling and quiet NaNs, signed zeros and subnormals.
    raw = torch.randint(
        -32768, 32768, (rows, 1, 248320), dtype=torch.int16, device="cuda"
    )
    x = raw.view(torch.bfloat16)
    saved = raw.clone()
    y = pick.select(x)
    assert y.dtype == torch.long and y.shape == (rows, 1)
    assert torch.equal(y, x[:, -1].float().argmax(-1, keepdim=True))
    assert torch.equal(raw, saved)
    x.fill_(-torch.inf)
    cols = [
        0,
        1,
        7,
        8,
        31,
        32,
        127,
        128,
        255,
        256,
        257,
        8191,
        8192,
        247807,
        248063,
        248064,
        248319,
    ]
    rows_idx = torch.arange(rows, device="cuda")
    for offset in (0, len(cols) - 1):
        winners = torch.tensor(
            [cols[(i + offset) % len(cols)] for i in range(rows)], device="cuda"
        )
        x.fill_(-torch.inf)
        x[rows_idx, 0, winners] = 2
        x[:, :, 248319] = 2
        assert torch.equal(pick.select(x).flatten(), winners)
    assert torch.equal(
        y, saved.view(torch.bfloat16)[:, -1].float().argmax(-1, keepdim=True)
    )


def test_special_values_and_captured_storage(gb10):
    pick = mod(gb10)
    x = torch.full((8, 1, 248320), -torch.inf, device="cuda", dtype=torch.bfloat16)
    x[0].fill_(-0.0)
    x[0, 0, 1] = 0.0
    x[1, 0, 255] = float("inf")
    x[1, 0, 256] = float("nan")
    x[1, 0, -1] = float("nan")
    x[2, 0, 1] = 0.0
    x[2, 0, -1] = torch.nan
    x[3, 0, 0] = float("inf")
    x[3, 0, 256] = float("inf")
    x[4, 0, :4].view(torch.int16).copy_(
        torch.tensor([-32767, -32768, 0, 1], device="cuda", dtype=torch.int16)
    )
    x[5, 0, 1023] = float("inf")
    x[5, 0, 1024] = float("inf")
    x[6, 0, 511] = -0.0
    x[6, 0, 512] = 0.0
    bank = pick.Prepared([x])
    gold = x[:, -1].float().argmax(-1, keepdim=True)
    assert torch.equal(pick.select(x), gold)
    assert torch.equal(bank.lookup(x), gold)
    assert bank.lookup(x.clone()) is None
    x.fill_(0)
    x[0, 0, 248319] = 1
    assert torch.equal(bank.lookup(x), x[:, -1].float().argmax(-1, keepdim=True))
    assert bank.hits == 2
    side = torch.cuda.Stream()
    with torch.cuda.stream(side), pytest.raises(RuntimeError, match="stream"):
        bank.lookup(x)
    x.set_(x.clone())
    with pytest.raises(RuntimeError, match="storage"):
        bank.lookup(x)


def test_alignment_and_stride(gb10):
    pick = mod(gb10)
    x = torch.empty((3, 1, 248320), device="cuda", dtype=torch.bfloat16)
    for bad in (
        x.float(),
        x[:, :, :-1],
        x[::2],
        torch._neg_view(x),
        x[:, :, 0:0],
        x.flatten()[1:248321].view(1, 1, -1),
        x[:0],
        x.view(3, -1),
    ):
        with pytest.raises(ValueError):
            pick.select(bad)


def test_bound_scratch_is_guarded(gb10):
    pick = mod(gb10)
    x = torch.zeros((2, 1, 248320), device="cuda", dtype=torch.bfloat16)
    bank = pick.Prepared([x, x])
    assert bank.nbytes == 2 * (970 * 4 + 8)
    y = bank.lookup(x)
    y.set_(y.clone())
    with pytest.raises(RuntimeError, match="private"):
        bank.lookup(x)
    assert bank.hits == 1
