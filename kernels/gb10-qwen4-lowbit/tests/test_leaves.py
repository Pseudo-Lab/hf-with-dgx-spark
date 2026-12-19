"""One target correction or bonus, with a single pair of alternatives at the end."""

from importlib import import_module

import pytest


@pytest.mark.parametrize("depth", range(1, 7))
@pytest.mark.parametrize("fixed", [True, False])
def test_leaf_decisions(kernel, depth, fixed):
    mod = import_module(kernel.__name__ + ".leaves")
    guesses = list(range(1, depth + 1)) + [500]
    for k in range(depth):
        for token in (500, 700, 248044, 248046, guesses[k]):
            picks = guesses[:-1] + [600, 601]
            picks[k] = token
            n, last, other = mod.decide(guesses, picks, fixed)
            if token == guesses[k]:
                assert (n, last, other) == (depth + 1, depth + 1, False)
            elif k == depth - 1 and token == 500:
                assert (n, last, other) == (depth + 1, depth + 2, True)
            else:
                assert (n, last, other) == (k + 1, k + 1, False)
    for eos in (248044, 248046):
        guesses[-1] = eos
        picks = guesses[:-2] + [eos, 500, 600]
        assert mod.decide(guesses, picks, fixed) == (
            (depth + 1, depth + 2, True) if fixed else (depth, depth, False)
        )
        guesses[-2] = eos
        guesses[-1] = 700
        assert mod.decide(guesses, picks, fixed) == (
            (depth + 1, depth + 1, False) if fixed else (depth, depth, False)
        )


def test_rejected_leaves(kernel):
    mod = import_module(kernel.__name__ + ".leaves")
    mod.validate((1, 3, 6))
    for invalid in (None, (), True, (True,), [2], (0,), (1, 1), (7,), (-1,), (1.0,)):
        with pytest.raises(ValueError):
            mod.validate(invalid)
    for guesses, picks in (
        ([], [1]),
        ([3], [1, 2]),
        ([3, 4], [1, 2]),
        ([3] * 8, [1] * 9),
    ):
        with pytest.raises(ValueError):
            mod.decide(guesses, picks, False)
    for stem in (True, -1, 2, 6, 7):
        with pytest.raises(ValueError):
            mod.target.Block(None, 3, (), _stem=stem)


def test_lexical_rewind_preserves_previous_layer(kernel, monkeypatch):
    import torch

    mod = import_module(kernel.__name__ + ".leaves")
    layer0 = torch.tensor(101)
    words, states = torch.zeros(2, dtype=torch.long)
    undo = [[(layer0, torch.tensor(3))], [(layer0, torch.tensor(20))]]

    def forward(runner, layer, x, ids, history, *, early):
        assert early is None
        assert layer0.item() == 101
        if history:
            for j, snap in enumerate(history, 1):
                snap.extend(((words, torch.tensor(j)), (states, torch.tensor(5 * j))))
            words.fill_(2)
            states.fill_(10)
        else:
            assert (words.item(), states.item()) == (1, 5)
            words.fill_(9)
            states.fill_(45)
        return x

    monkeypatch.setattr(mod.lexical, "forward", forward)
    ids = torch.tensor([1, 2, 9])
    assert torch.equal(mod.lexical_pair(None, None, ids, ids, undo, 1), ids)
    assert layer0.item() == 101 and (words.item(), states.item()) == (9, 45)


def test_leaf_shortlist(kernel, monkeypatch):
    from types import SimpleNamespace

    import torch

    d = kernel.draft
    ids = torch.arange(250, 378).reshape(1, -1).flip(-1)
    model = SimpleNamespace(lm_head=SimpleNamespace(packed=object()))
    p = SimpleNamespace(
        rust_shortlist=True,
        head=SimpleNamespace(select128=lambda scores: ids),
        runner=SimpleNamespace(model=model),
    )
    z = torch.zeros(1, 2048)
    values = torch.full((1, 128), -100.0, dtype=torch.bfloat16)
    monkeypatch.setattr(d.shortlist, "rescore", lambda x, w, index: values)
    for a, b in ((0.0, 0.0), (1.0, 2.0), (20.0, -0.5), (1.0, -2.0)):
        values[0, 2] = a
        values[0, 81] = b
        p.alternate = None
        first = d.Adaptive.select(p, z, None)
        original = p.probability
        p.alternate = torch.zeros_like(first)
        chosen = d.Adaptive.select(p, z, None)
        assert torch.equal(chosen, first)
        assert chosen.item() == ids[0, 2 if a >= b else 81].item()
        assert p.alternate.item() == ids[0, 81 if a >= b else 2].item()
        assert p.probability.shape == (1, 2)
        assert torch.equal(
            p.probability[:, :1].view(torch.int32), original.view(torch.int32)
        )
        assert p.probability[0, 1] == values.float().softmax(-1)[0, 81 if a >= b else 2]


@pytest.mark.parametrize("room", range(2, 10))
def test_leaf_confidence(kernel, room):
    from types import SimpleNamespace

    import torch

    def trial(pair):
        last = torch.ones(1, 1, dtype=torch.long)
        calls = []

        def predict(take):
            calls.append(take)
            last.fill_(57 + len(calls))
            conf = 0.125 if len(calls) == 4 else 0.96875
            return torch.tensor([[conf, 0.015625 * len(calls)] if pair else [conf]])

        p = SimpleNamespace(
            last=last,
            predict=predict,
            depth=7,
            alternate=last.clone() if pair else None,
            guesses=torch.zeros(7, 1, dtype=torch.long),
        )
        guess, n = kernel.draft.Adaptive.propose(p, 6, room)
        if pair:
            assert p.secondary == 0.015625 * n
        return guess.tolist(), n, calls

    assert trial(False) == trial(True)


def test_leaf_minimum(kernel):
    from types import SimpleNamespace

    lib = import_module(kernel.__name__ + ".leaves")
    runner = SimpleNamespace(predictor=SimpleNamespace(alternate=object()))
    blocks = {2: SimpleNamespace(stem=2, runner=runner)}
    for value in (None, [], 1, True, -0.01, 1.01, float("inf"), float("nan")):
        with (
            pytest.raises(ValueError),
            lib.activate(runner, blocks, (2,), minimum=value),
        ):
            pytest.fail("Invalid probability")
    for value in (0.0, 0.125, 1.0):
        with (
            pytest.raises(InterruptedError),
            lib.activate(runner, blocks, (2,), minimum=value),
        ):
            assert runner._leaf_minimum == value and runner._branches == blocks
            with pytest.raises(RuntimeError), lib.activate(runner, blocks, (2,)):
                pass
            raise InterruptedError
        assert runner._branches is None and runner._leaf_minimum is None
