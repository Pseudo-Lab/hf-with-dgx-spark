"""All rollbacks, cached head buffers and fault injection on a CPU."""

import importlib
from types import SimpleNamespace

import pytest
import torch

import preflight_check as check


class State:
    device = torch.device("cpu")
    head = None

    def __init__(self):
        self.position = torch.zeros(1, dtype=torch.long)
        self.live = torch.tensor([0.0])
        self.out = torch.empty(1, 1, 1)
        self.steps = []

    def _prefill(self, ids):
        return SimpleNamespace(cache=ids.clone())

    def _load(self, cache, n):
        self.position.fill_(n)
        self.length = n
        self.live.zero_()

    def _step(self, token):
        i = self.length - 18
        assert int(token.item()) == 112 + (i - 1) * 23
        self.steps.append(i)
        self.length += 1
        self.position.add_(1)
        self.live.add_(i)
        return self.out.fill_(self.live.item())

    def _views(self, cache):
        yield "state", self.live, None


class Candidate:
    def __init__(self, width, fault=None, victim=1):
        self.width = width
        self.fault = fault
        self.victim = victim
        self.values = (
            torch.arange(1, width + 1, dtype=torch.float32).cumsum(0).view(-1, 1, 1)
        )
        self.commits = []

    def verify(self, now, guesses):
        assert guesses.shape == (self.width - 1, 1)
        return self.values

    def commit(self, state, take):
        assert state.length == 19 and state.live.item() == 0
        self.commits.append(take)
        state.position.add_(take)
        state.length += take
        state.live.fill_(self.values[take - 1].item())
        if take == self.victim:
            if self.fault == "cache":
                state.live.view(torch.int32).bitwise_xor_(1)
            if self.fault == "counter":
                state.position.sub_(1)
            if self.fault == "score":
                self.values[0].view(torch.int32).bitwise_xor_(1)


@pytest.mark.parametrize("width", [2, 3, 5, 8, 16, 32, 64])
@pytest.mark.parametrize("restart", [False, True])
def test_all_prefixes_and_output_reuse(kernel, width, restart):
    module = importlib.import_module(kernel.__name__ + ".stream")
    state = State()
    block = Candidate(width)
    module.Stream._preflight(state, block, restart=restart)
    wanted = list(range(1, width + 1))
    assert block.commits == wanted
    assert state.steps == (
        [i for n in wanted for i in wanted[:n]] if restart else wanted
    )
    if width >= 16:
        assert state.steps == check.schedule(width, restart)


@pytest.mark.parametrize("fault", ["cache", "counter", "score"])
@pytest.mark.parametrize("victim", (1, 2, 15, 16, 17, 31, 32, 33, 63, 64))
def test_fail_before_extending_a_bad_prefix(kernel, fault, victim):
    module = importlib.import_module(kernel.__name__ + ".stream")
    state = State()
    block = Candidate(64, fault, victim)
    with pytest.raises(RuntimeError):
        module.Stream._preflight(state, block)
    assert state.steps == block.commits == list(range(1, victim + 1))


def test_qualification_counts_and_hashes():
    for bad in (True, 2, 0, 16.0, 128):
        with pytest.raises(ValueError):
            check.schedule(bad, True)
    with pytest.raises(ValueError):
        check.schedule(16, 1)
    for w in check.WIDTHS:
        assert len(check.schedule(w, True)) == w * (w + 1) // 2
        assert len(check.schedule(w, False)) == w
    seq = [{"row": i} for i in range(64)]
    assert check.prefix_hashes(seq, 16) == check.prefix_hashes(seq, 64)[:16]
    with pytest.raises(ValueError):
        check.prefix_hashes(seq[1:], 32)
