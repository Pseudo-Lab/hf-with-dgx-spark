"""The fixed grid must cover all legal route histograms and preserve order."""

import importlib
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import check_ptx
import generate
import int8_panel_check as panel


def test_compact_count_abi():
    name = "compact_tiles"
    args = [f".param .u64 .ptr .align 1 {name}_param_{i}" for i in range(2)]
    args.append(f".param .u64 {name}_param_2")
    header = ".version 9.0\n.target sm_121\n.address_size 64\n"
    src = header + f".visible .entry {name}({', '.join(args)}) {{ret;}}\n"
    assert check_ptx.signatures(src) == {name: 3}
    with pytest.raises(ValueError, match="input slot"):
        check_ptx.signatures(
            src.replace(args[2], args[2].replace(".u64 ", ".u64 .ptr .align 1 "))
        )


@pytest.mark.parametrize("width", range(17, 129))
def test_every_job_count(kernel, width):
    slots = width * 8
    bound = kernel.front._job_bound(slots)
    for live in range(0, slots + 1, 8):
        # At fixed live count, e=256 distinct experts is the worst case,
        # but also check all lower values at the two limiting widths.
        for e in (
            [0, 1, 8, 32, 64, 128, 255, 256] if width not in (50, 128) else range(257)
        ):
            if e <= live:
                assert e + (live - e) // 32 <= bound
    assert bound <= min(slots, 280)
    if width == 50:
        assert bound == 260
    if width == 128:
        assert bound == 280
    for n in (bound, slots):
        assert kernel.front._tile_shape(NS(shape=(n, 33)), slots)
    assert not kernel.front._tile_shape(NS(shape=(bound - 1, 33)), slots)


@pytest.mark.parametrize("slots", [True, 0, 8, 128, 133, 257, 1023, 1032, None, 264.0])
def test_bad_bound(kernel, slots):
    with pytest.raises(ValueError):
        kernel.front._job_bound(slots)


@pytest.mark.parametrize(
    "n,tile,compact",
    [(16, 8, True), (32, 32, True), (33, 8, True), (50, 32, 1), (128, 32, None)],
)
def test_bad_batch(kernel, n, tile, compact):
    b = importlib.import_module(kernel.__name__ + ".batch")
    with pytest.raises(ValueError, match="compact_jobs"):
        b.Batch(None, n, expert_tile=tile, compact_jobs=compact)


@pytest.mark.parametrize(
    "width,tile,ok",
    [
        (1, 8, False),
        (32, 32, False),
        (50, 8, False),
        (33, 32, True),
        (50, 32, True),
        (128, 32, True),
    ],
)
def test_public_option(width, tile, ok, monkeypatch):
    class Parsed(Exception):
        pass

    def stop(*args, **kwargs):
        raise Parsed

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "generate.py",
            "unused",
            "--profile",
            "microscale",
            "--engine",
            "stream",
            "--batch-size",
            str(width),
            "--expert-tile",
            str(tile),
            "--compact-jobs",
            "input",
        ],
    )
    monkeypatch.setattr(generate.AutoTokenizer, "from_pretrained", stop)
    monkeypatch.setattr(generate.torch, "set_num_threads", lambda n: None)
    monkeypatch.setattr(generate.torch, "manual_seed", lambda n: None)
    with pytest.raises(Parsed if ok else SystemExit):
        generate.main()


def test_expected_compacted_graphs():
    assert panel.order(False, mixer=True, compact=True) == (
        "shared",
        "compact",
        "compact",
        "shared",
    )
    for profile in panel.queue.PROFILES:
        for slots in (50, 128):
            ordinary = panel.graph_calls(slots, "shared", profile, mixer=True)
            grouped = panel.graph_calls(slots, "compact", profile, mixer=True)
            assert grouped.count("compact_tiles") == 40
            assert [name for name in grouped if name != "compact_tiles"] == ordinary
            for i, name in enumerate(grouped):
                if name == "compact_tiles":
                    assert grouped[i + 1].endswith("_tiles_up")
                    assert grouped[i + 2].endswith("_tiles_down")
    with pytest.raises(ValueError):
        panel.order(False, compact=True)


@pytest.mark.parametrize("n", [33, 50, 64, 65, 96, 128])
def test_graph_changes_active_groups(gb10, n):
    dev = torch.device("cuda", torch.cuda.current_device())
    b = gb10.front.qualify(dev)
    full = torch.arange(256, dtype=torch.long, device=dev).view(32, 8)
    repeated = torch.arange(8, dtype=torch.long, device=dev).repeat(n, 1)
    maximal = torch.cat((full, repeated[32:]))
    ids = repeated.clone()

    def plan():
        return gb10.front._compact(b, gb10.front._gather(b, ids, tile=32))

    plan()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = plan()
    assert out.shape == (gb10.front._job_bound(n * 8), 33)
    for v in (maximal, repeated, maximal.flip(0), repeated):
        ids.copy_(v)
        out.fill_(-42)
        graph.replay()
        raw = gb10.front._gather(b, ids, tile=32)
        target = raw[raw[:, 0] >= 0]
        assert torch.equal(out[: len(target)], target)
        assert bool((out[len(target) :] == -1).all())
        if n == 128 and v is maximal:
            assert len(target) == 280
