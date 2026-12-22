"""Synthetic qualification of independent slots, including QSA lengths."""

import importlib
from types import SimpleNamespace

import pytest
import torch

import batch128_check as check


class Slot:
    def __init__(self):
        self.private = object()
        self.position = torch.zeros(1, dtype=torch.long)
        self.data = torch.zeros(192, dtype=torch.long)
        self.state = torch.zeros(1, dtype=torch.float32)
        self.loads = []
        self.calls = []

    def _views(self, cache):
        yield "keys", self.data[: self.length], None
        yield "tail", self.state, None

    def _prefill(self, seed):
        self.loads.append(seed.numel())
        return SimpleNamespace(cache=SimpleNamespace(keys=seed.clone()))

    def _load(self, base, n):
        self.data[:n].copy_(base.keys.view(-1))
        self.length = n
        self.position.fill_(n)
        self.state.fill_(float(base.keys[0, -1].item()))

    def _step(self, token):
        self.calls.append(self.length)
        i = int(self.position.item())
        self.data[i] = token.item()
        self.position.add_(1)
        self.length += 1
        self.state.mul_(-0.25).add_(float(token.item()))
        return (self.data[: i + 1].sum() + self.state).reshape(1, 1)


def fixture(n, fault=None):
    stream = Slot()
    members = [Slot() for _ in range(n)]
    ids = torch.arange(1, n + 1).view(n, 1)
    group = SimpleNamespace(runner=stream, slots=members, width=n, tokens=ids)

    def replay():
        values = []
        for slot, token in zip(members, ids, strict=True):
            values.append(slot._step(token))
            slot.length -= 1
        group.scores = torch.cat(values)
        if fault == "state":
            members[-1].state.view(torch.int32).bitwise_xor_(1)
        if fault == "token":
            ids[0].add_(1)
        if fault == "score":
            group.scores[0].view(torch.int32).bitwise_xor_(1)
        if fault == "alias":
            members[3].data = members[2].data
        if fault == "position":
            members[-2].position.add_(1)

    group.graph = SimpleNamespace(replay=replay)
    group._score = lambda full: group.scores
    return group


def seeds(n):
    return [(torch.arange(11 + j) * 71 + 39 + j).view(1, -1) for j in range(n)]


@pytest.mark.parametrize(
    "width", [17, 18, 19, 31, 32, 33, 49, 50, 63, 64, 65, 78, 127, 128]
)
def test_warmup_and_two_serial_walks(kernel, width):
    chains = importlib.import_module(kernel.__name__ + ".chains")
    group = fixture(width)
    starts = chains.Chains(group.runner, seeds(width))
    assert group.runner.loads == list(range(11, width + 11, 16))
    order = list(chains.slots(width))
    assert sorted(order) == list(range(width))
    assert order[:16] == list(range(15, 0, -2)) + list(range(14, -1, -2))
    with torch.inference_mode():
        warm, n = starts.warm(5)
        warm.keys.zero_()
        again, n2 = starts.warm(5)
        assert n == n2 == 11
        assert torch.equal(again.keys, seeds(1)[0])
    starts.check(group)
    lengths = list(range(11, 11 + width))
    assert group.runner.calls == lengths * 2
    assert [group.slots[i].length for i in order] == [n + 1 for n in lengths]
    assert sorted(s.position.item() for s in group.slots) == [n + 1 for n in lengths]


@pytest.mark.parametrize("kind", ["state", "score", "position", "alias", "token"])
def test_fail_closed(kernel, kind):
    chains = importlib.import_module(kernel.__name__ + ".chains")
    group = fixture(50, fault=kind)
    starts = chains.Chains(group.runner, seeds(50))
    with pytest.raises(RuntimeError, match="failed synthetic"):
        starts.check(group)


@pytest.mark.parametrize("step", range(4))
def test_direction_and_call_counts(step):
    old = step in (0, 3)
    sizes = list(range(11, 139))
    row = {
        "setup": "separate" if old else "chains",
        "lengths": sizes * 3 if old else sizes[::16],
        "positions": sizes if old else sizes * 2,
    }
    check.check_setup(row, step)
    for field in ("lengths", "positions"):
        with pytest.raises(ValueError):
            check.check_setup({**row, field: row[field][::-1]}, step)
    with pytest.raises(ValueError):
        check.check_setup(row, step ^ 1)


@pytest.mark.parametrize("end", [1, 10, 11])
def test_partial_overlap_at_the_end_of_a_slice(kernel, end):
    chains = importlib.import_module(kernel.__name__ + ".chains")
    group = fixture(32)
    base = SimpleNamespace(keys=torch.arange(11).view(1, 11))
    for slot in [group.runner, *group.slots]:
        slot._load(base, 11)
    storage = torch.zeros(30, dtype=torch.int64)
    group.slots[0].data = storage[:11]
    group.slots[1].data = storage[11:22]
    chains._disjoint(group)
    group.slots[1].data = storage[11 - end : 22 - end]
    with pytest.raises(RuntimeError, match="cache overlap"):
        chains._disjoint(group)


def test_unused_key_capacity_is_checked(kernel):
    chains = importlib.import_module(kernel.__name__ + ".chains")
    group = fixture(32)
    base = SimpleNamespace(keys=torch.arange(11).view(1, 11))
    for slot in [group.runner, *group.slots]:
        slot._load(base, 11)
        slot.prefixes = {
            3: SimpleNamespace(
                keys=torch.zeros(64),
                values=torch.zeros(64),
                groups=torch.zeros(16),
                tail=torch.zeros(4),
            )
        }
    chains._disjoint(group)
    whole = torch.empty(126)
    group.slots[0].prefixes[3].values = whole[:64]
    group.slots[16].prefixes[3].values = whole[62:]
    with pytest.raises(RuntimeError, match="cache overlap"):
        chains._disjoint(group)
