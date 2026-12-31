"""Check the public conversion flag even on CPU-only installations."""

import sys
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

import evidence as ev
import generate


@pytest.mark.parametrize(
    "opts",
    [
        [],
        ["--cached", "model.safetensors"],
        ["--profile", "channel4"],
        ["--profile", "lossless-plus"],
    ],
)
def test_reject_foreign_inputs(monkeypatch, capsys, opts):
    monkeypatch.setattr(
        sys, "argv", ["generate.py", "root", "--rust-expert-fit", *opts, "x"]
    )
    with pytest.raises(SystemExit) as exc:
        generate.main()
    assert exc.value.code == 2
    assert "--rust-expert-fit to build" in capsys.readouterr().err


@pytest.mark.parametrize("profile", ["expert4", "expert35"])
def test_bounded_scope(profile, tmp_path):
    a = SimpleNamespace(
        profile=profile,
        root=tmp_path,
        records=ev.OUT,
        cached=None,
        save_cache=tmp_path / "out",
        rust_expert_fit=True,
    )
    active = []
    writes = []

    @contextmanager
    def launch(counts):
        active.append(counts)
        try:
            yield counts
        finally:
            active.pop()

    def convert(root, mask):
        assert len(active) == 2 and root == tmp_path and len(mask) == 10240
        return "loaded"

    def save(m, path):
        assert not active and m == "loaded"
        writes.append(path)

    batches = {"expert4": 442, "expert35": 1360}[profile]
    n = 8 * batches + 16
    stats = {"panel_fit3": n, "panel_rank3": 4 * batches}
    api = SimpleNamespace(
        rust_viterbi=lambda: launch({"survivor_cyc3": n, "survivor_ple3": 2568}),
        rust_panel_fit=lambda: launch(stats),
        load_expert_widths=convert,
        save_cache=save,
    )
    assert generate.prepare(api, a) == "loaded"
    assert writes == [a.save_cache]
    assert a.expert_fit_calls == {**stats, "survivor_cyc3": n, "survivor_ple3": 2568}
    for key in ("panel_fit3", "panel_rank3"):
        stats[key] -= 1
        with pytest.raises(RuntimeError, match="Incomplete"):
            generate.prepare(api, a)
        stats[key] += 1
    assert writes == [a.save_cache] and not active
    for bad in ({"profile": "hybrid"}, {"cached": "w"}, {"rust_expert_fit": 1}):
        with pytest.raises(ValueError, match="rust-expert-fit"):
            generate.prepare(api, SimpleNamespace(**(vars(a) | bad)))


def test_payload_on_cpu(tmp_path):
    from hashlib import sha256

    import torch
    from safetensors.torch import save_file

    import expert_fit_run as job

    weights = {str(t): torch.arange(4, dtype=t).reshape(2, 2) for t in job.DTYPES}
    weights["zero"] = torch.tensor([-0.0, 0.0], dtype=torch.bfloat16)
    weights["empty"] = torch.empty(0, 3, dtype=torch.float16)
    weights["scalar"] = torch.tensor(3, dtype=torch.int64)
    meta = {"format": "local"}
    file = tmp_path / "tiny.safetensors"
    save_file(weights, file, metadata=meta)
    ref = job.payload.from_file(
        file,
        {
            "cache": sha256(file.read_bytes()).hexdigest(),
            "file_bytes": file.stat().st_size,
            "portable_bytes": sum(t.nbytes for t in weights.values()),
        },
    )
    assert job.digest(dict(reversed(weights.items())), meta) == ref
    weights["zero"].abs_()
    assert job.digest(weights, meta) != ref
