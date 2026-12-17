"""The 8-lane route ABI for long low-bit proposals and independent prompts."""

import importlib
import sys
from types import SimpleNamespace

import pytest
import torch

import generate


@pytest.mark.parametrize(
    "profile,flags",
    [
        ("ring-mid", ["--rust-w3"]),
        ("ring-fit3", ["--rust-cyclic"]),
        ("microscale", []),
        ("blend4", []),
        ("spread4", []),
        ("channel4", []),
    ],
)
@pytest.mark.parametrize(
    "args",
    [
        ["--batch-size", "50", "--skip-idle-experts", "--prefill-group", "16"],
        ["--mtp-wide", "--rust-draft", "--mtp-bits", "8", "4", "--prompt-lookup-127"],
        ["--mtp-wide", "--rust-draft", "--prompt-lookup-127", "--expert-tile", "32"],
        ["--batch-size", "128", "--expert-tile", "32"],
        [
            "--batch-size",
            "128",
            "--attn-tile",
            "32",
            "--expert-tile",
            "32",
            "--rust-mixer",
        ],
        ["--mtp-wide", "--rust-draft", "--prompt-lookup-127", "--rust-mixer"],
    ],
)
def test_packed_request(monkeypatch, profile, flags, args):
    class Parsed(Exception):
        pass

    def stop(*args, **kwargs):
        raise Parsed

    monkeypatch.setattr(
        sys,
        "argv",
        ["generate.py", "unused", "--profile", profile, *flags, *args, "prompt"],
    )
    monkeypatch.setattr(generate.AutoTokenizer, "from_pretrained", stop)
    monkeypatch.setattr(generate.torch, "set_num_threads", lambda n: None)
    monkeypatch.setattr(generate.torch, "manual_seed", lambda n: None)
    with pytest.raises(Parsed):
        generate.main()


@pytest.mark.parametrize(
    "flags",
    [
        ["--mtp-wide"],
        ["--mtp-wide", "--rust-draft", "--expert-tile", "64"],
        ["--mtp-wide", "--rust-draft", "--engine", "classic"],
    ],
)
def test_bad_packed_request(monkeypatch, flags):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "generate.py",
            "unused",
            "--profile",
            "microscale",
            *flags,
            "--prompt-lookup",
            "prompt",
        ],
    )
    with pytest.raises(SystemExit) as info:
        generate.main()
    assert info.value.code == 2


def test_layout_and_prompt_guards(kernel, monkeypatch):
    b = importlib.import_module(kernel.__name__ + ".batch")
    micro = kernel.microscale
    dev = torch.device("meta")
    monkeypatch.setattr(kernel.checks, "supported", lambda x: x == dev)

    def layer():
        up, dn = (micro.Expert(s, dev) for s in kernel.checks.PROJECTIONS)
        up.fragment_words = dn.fragment_words = True
        return SimpleNamespace(
            mlp=SimpleNamespace(experts=SimpleNamespace(up=up, down=dn))
        )

    blocks = [layer() for _ in range(40)]
    runner = SimpleNamespace(
        capacity=2048, device=dev, text=SimpleNamespace(layers=blocks), front=object()
    )
    b._wide_ready(runner)
    monkeypatch.setattr(kernel.front, "_check_tiles", lambda *_: True)
    b._tiled_ready(runner)

    class ReachedPackedRequest(Exception):
        pass

    def capture(r, seeds):
        assert r is runner and len(seeds) == 4
        raise ReachedPackedRequest

    group = SimpleNamespace(runner=runner, width=50)
    monkeypatch.setattr(b.prefill_group, "packed", capture)
    with pytest.raises(ReachedPackedRequest):
        b.prefill_group.qualify(group)
    runner.capacity = 4096
    b._wide_ready(runner, linked=True)
    with pytest.raises(ValueError):
        b._wide_ready(runner)
    blocks[-1].mlp.experts.up.fragment_words = False
    with pytest.raises(ValueError, match="ordinary"):
        b._tiled_ready(runner)
    with pytest.raises(ValueError, match="grouped experts"):
        b.prefill_group.qualify(group)
    with pytest.raises(ValueError):
        b._wide_ready(runner, linked=True)
    blocks[-1].mlp.experts.up = object()
    with pytest.raises(ValueError):
        b._wide_ready(runner, linked=True)


@pytest.mark.parametrize("m,k", [(1024, 2048), (2048, 512)])
@pytest.mark.parametrize("bits", [2, 3, 4])
def test_wide_slot_jobs(gb10, same, m, k, bits):
    device = torch.device("cuda", torch.cuda.current_device())
    if bits == 4:
        mod = gb10.microscale
        w = mod.Expert((12, m, k), device)
        w.low.random_(-(1 << 31), 1 << 31)
        raw = w.reference()
        w.fragment_words = True
    else:
        mod = importlib.import_module(gb10.__name__ + ".w3")
        w = gb10.trellis.Expert((12, m, k), bits, 128, device, cyclic=True)
        w.low.random_(-32768, 32768)
        w.high.random_(-32768, 32768)
        w.scale.uniform_(-0.5, 0.5)
        w.column.uniform_(0.25, 1.75)
        raw = w.reference()
        mod.transform(w, allow_w2=bits == 2)
    binding = gb10.front.qualify(device)
    for n in (17, 32, 64, 128):
        # Two experts occur in every row. At n=128 each needs all 16 jobs.
        varied = torch.rand(n, 10, device=device).argsort(1)[:, :6] + 2
        ids = torch.cat([torch.arange(2, device=device).expand(n, 2), varied], dim=1)
        ids = ids.gather(1, torch.rand(n, 8, device=device).argsort(dim=1))
        x = torch.randn(
            n if k == 2048 else n * 8, k, device=device, dtype=torch.bfloat16
        )
        vectors = x.repeat_interleave(8, 0) if k == 2048 else x
        control = torch.cat(
            [
                torch.bmm(raw[labels], v[:, :, None]).squeeze(-1)
                for labels, v in zip(ids, vectors.split(8), strict=True)
            ]
        )
        jobs = gb10.front._gather(binding, ids)
        same(mod.project(x, w, ids, jobs), control)
        if n <= 64:
            active = [i % 3 != 1 for i in range(n)]
            b = importlib.import_module(gb10.__name__ + ".batch")
            live = torch.tensor([b._mask(active)], dtype=torch.int64, device=device)
            jobs = gb10.front._gather(binding, ids, live=live)
            result = mod.project(x, w, ids, jobs)
            selected = torch.tensor(active, device=device).repeat_interleave(8)
            same(result[selected], control[selected])


@pytest.mark.parametrize(
    "profile,flags",
    [
        ("ring-mid", ["--rust-w3", "--rust-gate-kv"]),
        ("microscale", []),
    ],
)
@pytest.mark.parametrize(
    "extra",
    [
        [],
        ["--attn-tile", "32"],
        ["--attn-tile", "32", "--expert-tile", "32"],
        ["--attn-tile", "32", "--expert-tile", "32", "--rust-mixer"],
    ],
)
def test_cached_packed_queue(monkeypatch, profile, flags, extra):
    """Exercise the published 50-slot command through option validation."""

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
            "--cached",
            profile + ".safetensors",
            *flags,
            "--engine",
            "stream",
            "--batch-size",
            "50",
            "--capacity",
            "2048",
            "--max-new-tokens",
            "32",
            "--rust-delta",
            "--retain-prefill",
            "--prefill-group",
            "8",
            "--refill",
            "--skip-idle-experts",
            "--compact-tail",
            "--jsonl",
            *extra,
            *[f"Question {j}" for j in range(52)],
        ],
    )
    monkeypatch.setattr(generate.AutoTokenizer, "from_pretrained", stop)
    monkeypatch.setattr(generate.torch, "set_num_threads", lambda n: None)
    monkeypatch.setattr(generate.torch, "manual_seed", lambda n: None)
    with pytest.raises(Parsed):
        generate.main()
