"""Validate W3 gate selection before loading weights and unwind on failure."""

import sys
from types import SimpleNamespace

import pytest


@pytest.mark.parametrize("option", ["twin2", "shared4", "serial8", "twin16", "unknown"])
def test_requires_narrow(option, monkeypatch, capsys):
    import generate

    monkeypatch.setattr(
        sys, "argv", ["generate.py", "unused", "--w3-gate", option, "prompt"]
    )
    with pytest.raises(SystemExit) as ex:
        generate.main()
    assert ex.value.code == 2
    error = capsys.readouterr().err
    if option in ("twin16", "unknown"):
        assert "invalid choice" in error
    else:
        assert "--w3-gate requires --w3-narrow" in error


@pytest.mark.parametrize("mode", ["serial", "shared", "twin"])
@pytest.mark.parametrize("warps", [2, 4, 8])
def test_gate_scope(kernel, mode, warps):
    import generate

    flags = "layout mixed vocab32 bf16 vocab128 experts rows state qsa shared"
    args = SimpleNamespace(
        w3_narrow=True, w3_gate=None, **{"linked_" + k: False for k in flags.split()}
    )
    f = kernel.front
    assert not f._W3_NARROW.get()
    assert f._W3_GATE.get() is None
    with generate._linked_options(kernel, args):
        assert f._W3_NARROW.get() and f._W3_GATE.get() is None
    args.w3_gate = mode + str(warps)
    with (
        pytest.raises(RuntimeError, match="capture failed"),
        generate._linked_options(kernel, args),
    ):
        assert f._W3_NARROW.get() and f._W3_GATE.get() == (mode, warps)
        raise RuntimeError("capture failed")
    assert not f._W3_NARROW.get() and f._W3_GATE.get() is None
