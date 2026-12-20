"""Test tier selection, graph ownership and correction boundaries without a model."""

import gc
import weakref
from types import SimpleNamespace

import pytest
import torch


class FakeBinary(torch.nn.Module):
    def __init__(self, w, *, group, single_row):
        super().__init__()
        assert single_row and group == 256
        self.register_buffer("codes", w)
        self.nbytes = w.nbytes

    def select128(self, scores):
        raise NotImplementedError


def test_only_confirmed(kernel):
    policy = kernel.draft._Tiers(frozenset({200, 310}), ("s", 8), ("l", 16))
    x = SimpleNamespace()
    # IDs outside both tables and rejected speculative tokens must not trigger.
    policy.begin(x, [0, 8, 418])
    guesses = [41, 3, 310]
    policy.commit(x, guesses[:2], 2)
    assert (x.graphs, x.predictions, policy.expanded_at) == ("s", 8, None)
    policy.commit(x, [4, 200, 8], 5)
    assert (x.graphs, x.predictions, policy.expanded_at) == ("l", 16, 5)
    policy.commit(x, [0, 310], 7)
    assert policy.expanded_at == 5
    policy.begin(x, [1, 200])
    assert (x.graphs, x.predictions, policy.expanded_at) == ("l", 16, 0)
    policy.begin(x, [1])
    assert (x.graphs, x.predictions, policy.expanded_at) == ("s", 8, None)


def head(kernel):
    large = torch.arange(512)
    small = large[::2]
    w = torch.arange(512).view(-1, 1)
    binary = SimpleNamespace(BinaryDraft=FakeBinary)
    with pytest.raises(ValueError, match="strictly nested"):
        kernel.draft._TieredDraft(w, small, large, "cpu", binary)
    return kernel.draft._TieredDraft(w, large, small, "cpu", binary)


def test_bank_lifetime(kernel):
    h = head(kernel)
    assert not h.training and not h.narrow.training
    assert h.nbytes == 2 * (512 + 256) * 8
    assert h.extra == frozenset(range(1, 512, 2))
    eos = torch.tensor([486, 504])
    saved = []

    def record(lengths):
        saved.append((weakref.ref(p.search_eos), p.search_eos.tolist()))
        p.graphs = {k: len(saved) for k in lengths}
        p.predictions = p.graphs.copy()

    p = SimpleNamespace(
        head=h,
        runner=SimpleNamespace(eos=eos),
        search_eos=h.local_eos(eos),
        tokens=torch.zeros((1, 8), dtype=torch.long),
        h=torch.zeros((1, 8, 4)),
        width=8,
        position=torch.tensor(0),
        compact_graphs=False,
        _capture=record,
    )
    kernel.draft.Adaptive.capture(p)
    gc.collect()
    assert [q[1] for q in saved] == [[486, 504], [243, 252]]
    assert all(row[0]() is not None for row in saved)
    assert p.head is h and p.graphs[0] == 1
    p.tiers.begin(p, [4, 6])
    assert p.graphs[0] == 2
    p.tiers.commit(p, [1], 1)
    assert p.graphs[0] == p.predictions[0] == 1
    assert p.search_eos is saved[0][0]()
    with pytest.raises(ValueError, match="EOS"):
        h.narrow.local_eos(torch.tensor([485, 504]))


@pytest.mark.parametrize(
    "override",
    [{"depth": 5}, {"ko_prefix": 32768}, {"tiered": 1}, {"rust_shortlist": False}],
)
def test_invalid_options(kernel, tmp_path, override):
    options = {
        "depth": 7,
        "adaptive": True,
        "binary": SimpleNamespace(BinaryDraft=FakeBinary),
        "rust_shortlist": True,
        "tiered": True,
        "ko_prefix": 65536,
    }
    with pytest.raises(ValueError, match="tiered"):
        kernel.load_mtp(tmp_path, **(options | override))
