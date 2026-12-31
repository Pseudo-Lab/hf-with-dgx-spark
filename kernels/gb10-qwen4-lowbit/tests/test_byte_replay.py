"""The standalone attention replay must pass the stream owning the inputs."""

from types import SimpleNamespace as Namespace

import torch

import byte_attention_run as run


def test_cold_stream(monkeypatch):
    text, stream = object(), object()
    device = torch.device("cuda:0")
    api = Namespace(__name__="local", front=Namespace(qualify=lambda dev: dev))
    model = Namespace(model=Namespace(language_model=text))
    modules = {
        "local.signed": Namespace(Tables=lambda t: t),
        "local.byteproj": Namespace(qualify=lambda t: None),
    }

    def current(dev):
        assert dev == device
        return stream

    def cold(local, runner, widths, k, *, experiment):
        assert local is api and experiment is run.check
        assert runner.stream is stream
        assert runner.text is runner.signed is text
        assert runner.device == runner.front == device
        return [(k, n) for n in widths]

    monkeypatch.setattr(run, "importlib", Namespace(import_module=modules.__getitem__))
    monkeypatch.setattr(torch.cuda, "current_stream", current)
    monkeypatch.setattr(run.signed_probe, "cold", cold)
    assert run.micro(api, model) == [(k, n) for k in (2048, 4096) for n in range(1, 9)]
