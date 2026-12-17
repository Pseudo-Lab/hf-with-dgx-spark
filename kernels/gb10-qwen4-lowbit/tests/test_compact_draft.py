"""The adaptive draft may omit rows. Only original vocabulary ids reach rescoring."""

from types import SimpleNamespace

import pytest
import torch


def _literal(parts):
    return parts[0]


def test_hangul_prefix_layout(kernel):
    words = {str(i): i for i in range(8320)}
    for k, text in enumerate(("A국", " ᄒ", "↔ㅗa", "힣", "𐇲", "英", "#"), start=8300):
        del words[str(k)]
        words[text] = k
    ids = kernel.draft._draft_indices(words, 8192, _literal, size=8352)
    expected = [*range(8192 + 28), 8300, 8301, 8302, 8303, *range(8320, 8352)]
    assert ids.tolist() == expected
    assert len(ids) % 32 == 0
    assert ids.device.type == "cpu" and ids.dtype == torch.long
    assert (
        ids.tolist()
        == kernel.draft._draft_indices(
            dict(reversed(list(words.items()))), 8192, _literal, size=8352
        ).tolist()
    )


@pytest.mark.parametrize("bad", [8192, 8195, 8352, 8512, -1, False, 8194.0])
def test_dense_token_ids(kernel, bad):
    words = {str(i): i for i in range(8195)}
    words["8194"] = bad
    with pytest.raises(ValueError, match="dense"):
        kernel.draft._draft_indices(words, 8192, _literal, size=8224)


@pytest.mark.parametrize("n", [None, True, 0, -1, 8192.0, 8191, 8193, "16384"])
def test_supported_sizes(kernel, n):
    with pytest.raises(ValueError, match="prefix"):
        kernel.draft._draft_indices({}, n, _literal)


def test_wrong_vocab(kernel, tmp_path):
    (tmp_path / "tokenizer-compat").mkdir()
    (tmp_path / "tokenizer-compat" / "vocab.json").write_text("{}")
    with pytest.raises(ValueError, match="tokenizer-compat"):
        kernel.draft._draft_rows(tmp_path, 8192)


@pytest.mark.parametrize(
    "kwargs",
    [
        {
            "adaptive": False,
            "depth": 1,
            "binary": SimpleNamespace(BinaryDraft=object),
            "ko_prefix": 8192,
        },
        {"adaptive": True, "depth": 5, "ko_prefix": 8192},
        {"adaptive": True, "depth": 7, "binary": object(), "ko_prefix": 8192},
        {
            "adaptive": True,
            "depth": 7,
            "binary": SimpleNamespace(BinaryDraft=object),
            "ko_prefix": 8192.0,
        },
    ],
)
def test_adaptive_binary_only(kernel, tmp_path, kwargs):
    with pytest.raises(ValueError, match="ko_prefix"):
        kernel.load_mtp(tmp_path, **kwargs)


@pytest.mark.parametrize("single", [False, True])
def test_remap_before_ranking(kernel, monkeypatch, single):
    calls = []

    class Search(torch.nn.Module):
        def __init__(self, weight, *, group, single_row=False):
            super().__init__()
            assert group == 256 and single_row is single
            self.register_buffer("packed", weight)
            self.nbytes = weight.nbytes

        def select128(self, scores):
            calls.append(scores.shape)
            return scores.topk(128, dim=-1, sorted=False).indices

        def project(self, z):
            return self.packed[:, 0].view(1, -1).expand(z.shape[0], -1)

    rows = torch.arange(0, 480, 3)
    matrix = torch.arange(480).view(-1, 1)
    with torch.inference_mode():
        head = kernel.draft._CompactDraft(
            matrix, rows, "cpu", SimpleNamespace(BinaryDraft=Search), single_row=single
        )
        assert not head.training and not head.search.training
        assert head.nbytes == rows.nbytes * 2
        assert not head.ids.is_inference()
        target = object()
        fake = SimpleNamespace(
            head=head,
            rust_shortlist=single,
            runner=SimpleNamespace(
                model=SimpleNamespace(lm_head=SimpleNamespace(packed=target))
            ),
        )

        def rescore(z, w, ids):
            assert w is target
            assert ids.shape == (2, 128)
            assert all(sorted(row.tolist()) == rows[-128:].tolist() for row in ids)
            return -(ids.float() - torch.tensor([[120.0], [288.0]])).abs()

        monkeypatch.setattr(kernel.draft.shortlist, "rescore", rescore)
        z = torch.zeros((2, 1))
        result = kernel.draft.Adaptive.select(fake, z, head.project(z))
        assert result.tolist() == [[120], [288]]
        assert calls == ([(2, 160)] if single else [])
        assert fake.probability.shape == (2, 1)
        assert torch.all((fake.probability > 0) & (fake.probability <= 1))
        # The two original IDs exceed the compact score array's width.
        special = torch.tensor([471, 477])
        local = head.local_eos(special)
        assert local.tolist() == [157, 159]
        assert torch.equal(head.remap(local), special)
        masked = head.project(z).clone().float()
        masked.index_fill_(1, local, -torch.inf)
        assert torch.isneginf(masked).sum() == 4
        for absent in ([-1], [475], [478], [480]):
            with pytest.raises(ValueError, match="EOS"):
                head.local_eos(torch.tensor(absent))
        rows.fill_(0)
        assert head.remap(torch.tensor([4])).item() == 12
        head.ids.fill_(9999)
        with pytest.raises(ValueError, match="Changed draft"):
            head.remap(torch.tensor([4]))
        head.ids = head.ids.clone()
        with pytest.raises(ValueError, match="Changed draft"):
            head.remap(torch.tensor([4]))
