"""Cover each possible shifted MTP input length, including irregular prefixes."""

from types import SimpleNamespace

import pytest
import torch


@pytest.mark.parametrize("width,count", [(128, 20), (256, 21), (512, 22), (1024, 23)])
def test_graph_set(kernel, monkeypatch, width, count):
    draft = kernel.draft
    selected = draft._draft_lengths(width)
    assert len(set(selected)) == len(selected) == count
    assert selected[:17] == tuple(range(17)) and selected[-1] == width
    p = draft.Adaptive.__new__(draft.Adaptive)
    p.width = width
    p.compact_graphs = True
    p.direct = []
    p.tiers = None
    replayed = []
    p.graphs = {
        n: SimpleNamespace(replay=lambda n=n: replayed.append(n)) for n in selected
    }
    p.predictions = {n: n for n in selected}
    p.body = lambda n: n
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    for n in range(width + 1):
        assert p.predict(n) == n
    assert replayed == list(selected)
    assert p.direct == [n for n in range(width + 1) if n not in selected]
    p.tiers = object()
    with pytest.raises(RuntimeError):
        p.predict(17)
    p.tiers = None
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with pytest.raises(RuntimeError):
        p.predict(17)
    del p.graphs[16]
    for n in (-1, 16, width + 1):
        with pytest.raises(KeyError):
            p.predict(n)
    p.compact_graphs = False
    with pytest.raises(KeyError):
        p.predict(17)


def test_setup_rejects_other_drafts(kernel):
    for width in (64, 511, 1025, 128.0, True):
        with pytest.raises(ValueError):
            kernel.draft._draft_lengths(width)
    for flag in (True, 0, 1, ""):
        with pytest.raises(ValueError, match="compact_graphs"):
            kernel.load_mtp(None, compact_graphs=flag)


def test_no_compact_vocabulary(kernel):
    d = kernel.draft
    p = d.Adaptive.__new__(d.Adaptive)
    p.tokens = torch.zeros((1, 128), dtype=torch.long)
    p.h = torch.zeros((1, 128, 2))
    p.width = 128
    p.position = torch.tensor([17])
    p.compact_graphs = True
    for cls in (d._CompactDraft, d._TieredDraft):
        p.head = cls.__new__(cls)
        with pytest.raises(ValueError, match="one full draft"):
            p.capture()
