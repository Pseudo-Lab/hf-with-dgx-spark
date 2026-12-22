"""Independent token-space path check, including uncorrected winners."""

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

import generate


def example(seed):
    g = torch.Generator().manual_seed(911 + seed)
    ids = torch.stack([torch.randperm(128, generator=g) * 1937 for _ in range(7)])
    base = torch.randn(7, 128, generator=g, dtype=torch.bfloat16)
    delta = torch.randn(7, 16, 16, generator=g, dtype=torch.bfloat16)
    if seed == 0:
        base.zero_()
        base[:, 1::2].fill_(-0.0)
        base[0, :16] = 10
        delta[0].fill_(-20)
        delta[1].fill_(20)
    if seed == 1:
        delta.zero_()
        for i in range(7):
            base[i, (0, 15, 16, 31, 32, 64, 127)[i]] = 64
    if seed == 2:
        base[0, 0] = float("inf")
        base[1].fill_(float("-inf"))
        base[2, :17] = torch.finfo(torch.bfloat16).tiny
        base[3, 35] = float("nan")
        base[4].fill_(-0.0)
        base[5] = torch.arange(128).short().view(torch.bfloat16)
        base[6, :] = 1
    return base, ids, delta


def oracle(base, ids, delta):
    # Recreate every position independently in token order. No sort by score
    # and no reliance on CUDA's tie preference for the topk of a full head.
    path = []
    corrected = base.float()
    for i in range(7):
        pred = (
            0
            if not i
            else next(
                (k for k, idx in enumerate(ids[i - 1, :16]) if idx == path[-1]), None
            )
        )
        corrected[i, :16] += delta[i, pred].float() if pred is not None else 0.0
        order = ids[i].argsort()
        path.append(ids[i, order][corrected[i, order].argmax()].item())
    return torch.tensor(path).view(7, 1), corrected


def same(got, want):
    for a, b in zip(got, want, strict=True):
        assert a.dtype == b.dtype and a.shape == b.shape
        assert torch.equal(a.cpu().view(torch.uint8), b.cpu().view(torch.uint8))


def test_cpu_reference(monkeypatch):
    monkeypatch.syspath_prepend(Path(__file__).resolve().parents[1] / "torch-ext")
    from gb10_qwen4_lowbit import dflux

    for i in range(37):
        inputs = example(i)
        same(dflux.reference(*inputs), oracle(*inputs))
    with pytest.raises(ValueError):
        dflux._path(*inputs)


@pytest.mark.parametrize(
    "cost,ko",
    [(None, None), (4, None), (4, 65536), (20, None), (24, 32768), (None, 32768)],
)
@pytest.mark.parametrize("shared", [False, True])
def test_cli(monkeypatch, tmp_path, cost, ko, shared):
    def parsed(args):
        raise LookupError(args)

    monkeypatch.setattr(generate, "grouped_conditions", parsed)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "generate.py",
            "root",
            "--dflux",
            str(tmp_path),
            "--dflux-bits",
            "4",
            *(["--dflux-shared-graph"] if shared else []),
            *(["--dflux-cost", str(cost)] if cost else []),
            *(["--draft-ko-prefix", str(ko)] if ko else []),
            "hello",
        ],
    )
    with pytest.raises(LookupError) as info:
        generate.main()
    args = info.value.args[0]
    assert args.rust_draft and args.adaptive and args.capacity == 2048
    assert args.dflash == args.dflux == tmp_path
    api = Mock()
    api.dense.INT8_MODES = ("hybrid",)
    module = object()
    monkeypatch.setattr(generate, "package", lambda n: module)
    result = generate.options(api, SimpleNamespace(_gb10_dense="extended"), args)
    api.load_dflux.assert_called_once_with(
        Path("root"),
        tmp_path,
        rust=module,
        block_bits=4,
        **({"shared_graph": True} if shared else {}),
        **({"cost": cost} if cost else {}),
        **({"ko_prefix": ko} if ko else {}),
    )
    assert result["draft"] is api.load_dflux.return_value
    api.load_dflash.assert_not_called()
    api.load_mtp.assert_not_called()


@pytest.mark.parametrize(
    "flags",
    [
        ["--dflux-shared-graph"],
        ["--dflash", "dir", "--dflux-shared-graph"],
        ["--dflux-bits", "8"],
        ["--dflux-cost", "4"],
        ["--dflux", "dir", "--dflux-cost", "0"],
        ["--dflash", "dir", "--dflux-cost", "4"],
        ["--dflux", "dir", "--draft-ko-prefix", "8193"],
        ["--dflux", "dir", "--capacity", "4096"],
        ["--dflux", "dir", "--dflash-depth", "7"],
        ["--dflux", "dir", "--dflash", "other"],
        ["--dflux", "dir", "--dflash-bits", "4"],
        ["--dflux", "dir", "--mtp-wide"],
        ["--dflux", "dir", "--engine", "classic"],
        ["--dflux", "dir", "--batch-size", "2"],
    ],
)
def test_cli_rejects(monkeypatch, flags):
    monkeypatch.setattr(sys, "argv", ["generate.py", "root", *flags, "x"])
    with pytest.raises(SystemExit) as e:
        generate.main()
    assert e.value.code == 2


def test_guard_file(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(Path(__file__).resolve().parents[1] / "torch-ext")
    from gb10_qwen4_lowbit import dflux

    (tmp_path / "model.safetensors").write_bytes(b"unexpected model")
    with pytest.raises(ValueError, match="pinned"):
        dflux.load_dflux(tmp_path, tmp_path, rust=Mock())
    for kwargs in (
        {"block_bits": 5},
        {"fused": 1},
        {"shared_graph": 1},
        {"block_bits": True},
        {"cost": 0},
        {"cost": 4.0},
        {"cost": False},
        {"ko_prefix": True},
        {"ko_prefix": 65},
    ):
        with pytest.raises(ValueError, match="GB10"):
            dflux.load_dflux(tmp_path, tmp_path, rust=Mock(), **kwargs)


def test_width_policy(monkeypatch):
    monkeypatch.syspath_prepend(Path(__file__).resolve().parents[1] / "torch-ext")
    from gb10_qwen4_lowbit.parallel import width_for

    import dflux_decision as survey

    rng = torch.Generator().manual_seed(773)
    wins = 0
    for room in range(2, 16):
        for p in torch.rand(64, 7, generator=rng).tolist():
            old = width_for(p, room)
            new = width_for(p, room, cost=4)
            assert old == survey.width(p, room, 8)
            assert new == survey.width(p, room, 4)
            for c in (20, 24):
                assert width_for(p, room, cost=c) == survey.width(p, room, c) <= old
            assert old <= new <= room
            wins += int(new > old)
    assert wins > 0
    with pytest.raises(ValueError):
        width_for([1.0] * 7, 8, cost=1)


def test_global_ids_and_eos(monkeypatch):
    monkeypatch.syspath_prepend(Path(__file__).resolve().parents[1] / "torch-ext")
    from gb10_qwen4_lowbit import dflux, draft

    # Only odd token IDs are present. EOS is near the top of the compact table.
    mapping = torch.arange(1, 321, 2)
    binary = SimpleNamespace(
        BinaryDraft=lambda w, group: SimpleNamespace(
            project=lambda z: torch.arange(len(w), dtype=z.dtype).repeat(7, 1)
        )
    )
    head = draft._CompactDraft(torch.ones(321, 4), mapping, "cpu", binary)
    eos = torch.tensor([315, 319])
    mask = head.local_eos(eos)
    assert mask.tolist() == [157, 159]
    key = "proposal.residual_corrector."
    weights = {
        key + n: torch.zeros(321, 8)
        for n in ("predecessor_codebook", "successor_codebook")
    }
    weights[key + "hidden_projection.weight"] = torch.zeros(8, 4)
    probe = SimpleNamespace(
        head=head,
        search_eos=mask,
        runner=SimpleNamespace(
            model=SimpleNamespace(lm_head=SimpleNamespace(packed=None))
        ),
        weights=weights,
        fused=False,
    )

    def rescore(z, w, ids):
        assert ids.shape == (7, 128)
        assert ((ids % 2) == 1).all() and not torch.isin(ids, eos).any()
        return ids.float()

    monkeypatch.setattr(dflux.shortlist, "rescore", rescore)
    ids, p = dflux.DFlux.select(probe, torch.ones(7, 4), torch.tensor([42]))
    assert ids.flatten().tolist() == [317] * 7
    assert torch.isfinite(p).all()
    head.ids[1] = 3
    with pytest.raises(ValueError, match="mapping"):
        dflux.DFlux.select(probe, torch.ones(7, 4), torch.tensor([42]))


def test_cuda_path(gb10):
    from importlib import import_module

    api = import_module(gb10.__name__ + ".dflux")
    from contextlib import contextmanager

    @contextmanager
    def recording():
        mark = api.checks._CAPTURING.set(True)
        try:
            yield
        finally:
            api.checks._CAPTURING.reset(mark)

    raw = example(0)
    buffers = [t.cuda() for t in raw]
    api._qualify(buffers[0].device)
    same(api._path(*buffers), oracle(*raw))
    graph = torch.cuda.CUDAGraph()
    with recording(), torch.cuda.graph(graph):
        outputs = api._path(*buffers)
    for i in range(97):
        raw = example(i)
        for dst, src in zip(buffers, raw, strict=True):
            dst.copy_(src)
        for t in outputs:
            t.fill_(-47)
        graph.replay()
        expected = oracle(*raw)
        same(outputs, expected)
        same(api._path(*buffers), expected)
    for i in range(3):
        altered = buffers[:]
        altered[i] = altered[i][1:]
        with pytest.raises(ValueError):
            api._path(*altered)
        altered[i] = buffers[i].float()
        with pytest.raises(ValueError):
            api._path(*altered)
