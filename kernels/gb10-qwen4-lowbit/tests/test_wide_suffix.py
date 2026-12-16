"""Verify 16-position span proposal constraints without a checkpoint."""

import importlib
import sys
from types import SimpleNamespace

import pytest
import torch


def policy(kernel):
    return importlib.import_module(kernel.__name__ + ".wide_suffix").WideSuffix()


def packet(a, b=127):
    return [*range(11, 19), 101, 111, a, b, *range(205, 216)]


def test_long_two_previous_examples_and_tail(kernel):
    anchor = packet(100)[:8]
    data = packet(100) * 2 + anchor
    m = policy(kernel)
    assert m.continuation(data, 15) == tuple(packet(100)[8:])
    for k in range(15):
        n = min(7, k)
        assert m.continuation(data, k) == (
            tuple(packet(100)[8 : 8 + n]) if k >= 4 else ()
        )
    assert policy(kernel).continuation(packet(100) + anchor, 15) == ()
    assert policy(kernel).continuation(packet(100) + packet(101) + anchor, 15) == ()


@pytest.mark.parametrize("d", [-2, 0, 1, 95])
def test_repeated_field_continuation(kernel, d):
    data = [x for j in range(3) for x in packet(300 + d * j, 50 + j)]
    data += packet(100)[:8]
    assert policy(kernel).continuation(data, 15) == tuple(packet(300 + d * 3, 53)[8:])
    # Wrong stride, a changed delta, or an absent third occurrence
    # of the same pattern must not create a guessed wide span.
    for k in (0, 1):
        corrupt = data.copy()
        corrupt[10 + k] += 1
        assert len(policy(kernel).continuation(corrupt, 15)) <= 7
    assert len(policy(kernel).continuation([*data[:-8], 55, *data[-8:]], 15)) <= 7


@pytest.mark.parametrize("start", [248041, 248043, 248317])
def test_out_of_bounds_or_eos(kernel, start):
    data = [x for j in range(3) for x in packet(start + j)]
    assert len(policy(kernel).continuation(data + packet(1)[:8], 15)) <= 7


def test_incremental_matches_fresh_without_changing_ordinary_suffix(kernel):
    data = [x for j in range(15) for x in packet(100 + j)]
    for stride in (1, 7, 8, 16):
        m = policy(kernel)
        for end in range(1, len(data), stride):
            assert m.continuation(data[:end], 15) == policy(kernel).continuation(
                data[:end], 15
            )
        assert all(len(v) <= 8 for v in m.buckets.values())


@pytest.mark.parametrize(
    "room,storage,size,wide",
    [
        (16, 15, 15, True),
        (17, 15, 15, True),
        (15, 15, 15, False),
        (16, 7, 15, False),
        (18, 15, 14, False),
        (16, 15, 8, False),
    ],
)
def test_no_extra_neural_draft_or_unprepared_width(kernel, room, storage, size, wide):
    calls = []
    last = torch.tensor([[123]])

    def predict(take):
        calls.append(take)
        return torch.tensor(0.92 if len(calls) == 1 else 0.1)

    item = SimpleNamespace(
        depth=7,
        last=last,
        predict=predict,
        guesses=torch.empty((storage, 1), dtype=torch.long),
    )
    ids = list(range(123, 123 + size))
    chosen, steps = kernel.draft.Adaptive.propose(item, 16, room, ids)
    if wide:
        assert (
            chosen.flatten().tolist() == ids
            and calls == [16]
            and item.copied == 14
            and steps == 15
        )
    else:
        assert item.copied == 0 and steps == len(calls) <= 7 and len(chosen) < 8


def test_every_partial_prefix_and_eos(kernel):
    mod = importlib.import_module(kernel.__name__ + ".stream")
    draft = list(range(1, 16))
    for take in range(1, 17):
        target = draft + [41]
        for replacement in (90, 248044, 248046):
            target[take - 1] = replacement
            assert mod.accepted(draft, target, False) == take


def test_duplicate_graph_storage_keeps_both_halves(kernel):
    mod = importlib.import_module(kernel.__name__ + ".stream")
    runner = mod.Stream.__new__(mod.Stream)
    buf = torch.empty(8, 1, 1)
    runner.head = SimpleNamespace(select=buf.copy_)
    x = torch.arange(16, dtype=torch.float32).reshape(16, 1, 1)
    assert torch.equal(runner._screen(x), x)
    runner.predictor = kernel.draft.Adaptive.__new__(kernel.draft.Adaptive)
    runner.predictor.depth = 7
    runner.blocks = {8: None}
    with pytest.raises(ValueError):
        runner.enable_suffix(wide=True)
    runner.blocks[16] = None
    runner.enable_suffix(wide=True)
    assert runner._wide_suffix
    runner.enable_suffix()
    assert not runner._wide_suffix
    with pytest.raises(ValueError):
        runner.enable_suffix(False, wide=True)


@pytest.mark.parametrize(
    "flags",
    [
        [],
        ["--mtp-wide"],
        ["--rust-mtp7", "--capacity", "32767"],
        ["--rust-mtp7", "--batch-size", "3"],
    ],
)
def test_wide_flags_require_rust_stream(monkeypatch, flags):
    import generate

    monkeypatch.setattr(
        sys, "argv", ["generate.py", "not-a-model", "--wide-suffix", *flags, "prompt"]
    )
    with pytest.raises(SystemExit) as e:
        generate.main()
    assert e.value.code == 2


@pytest.mark.parametrize("capacity", [2048, 4096, 8192, 16384, 32768])
@pytest.mark.parametrize("suffix", ["--wide-suffix", "--double-suffix", "--suffix-127"])
def test_ranked_single_stream_cli(monkeypatch, capacity, suffix):
    import generate

    class Parsed(Exception):
        pass

    def stop(*args, **kwargs):
        raise Parsed

    flags = [
        "generate.py",
        "not-a-model",
        "--rust-mtp7",
        suffix,
        "--capacity",
        str(capacity),
    ]
    if suffix != "--wide-suffix":
        flags.extend(
            [
                "--expert-tile",
                "32",
                "--rust-attn-proj",
                "--attn-tile",
                "32",
                "--rust-mixer",
            ]
        )
    monkeypatch.setattr(sys, "argv", [*flags, "prompt"])
    monkeypatch.setattr(generate.AutoTokenizer, "from_pretrained", stop)
    monkeypatch.setattr(generate.torch, "set_num_threads", lambda n: None)
    monkeypatch.setattr(generate.torch, "manual_seed", lambda n: None)
    with pytest.raises(Parsed):
        generate.main()
