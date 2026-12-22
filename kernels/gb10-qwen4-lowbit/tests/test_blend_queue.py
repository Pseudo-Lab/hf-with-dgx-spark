"""Mixed packed rows keep one common route plan and projection-specific decoders."""

import importlib
from types import SimpleNamespace

import pytest
import torch

import packed_queue_check as queue


@pytest.mark.parametrize(
    "first,second", [(3, 4), (4, 3), (4, 4), (3, 3), (2, 4), (4, 2), (2, 3)]
)
def test_prompt_and_capture_choices(kernel, monkeypatch, first, second):
    batch = importlib.import_module(kernel.__name__ + ".batch")
    exp = importlib.import_module(kernel.__name__ + ".exponent")
    dev = torch.device("meta")
    monkeypatch.setattr(kernel.checks, "supported", lambda x: x == dev)

    def new(shape, bits):
        if bits == 4:
            obj = kernel.microscale.Expert(shape, dev)
        else:
            obj = kernel.trellis.Expert(shape, bits, 128, dev, cyclic=True)
            obj.rust_w2 = bits == 2
            obj.rust_w3 = bits == 3
        obj.fragment_words = True
        return obj

    a, b = kernel.checks.PROJECTIONS
    up, down = new(a, first), new(b, second)
    arms = SimpleNamespace(up=up, down=down)
    runner = SimpleNamespace(
        device=dev,
        text=SimpleNamespace(
            layers=[
                SimpleNamespace(mlp=SimpleNamespace(experts=arms)) for _ in range(40)
            ]
        ),
    )
    allow = {first, second} != {2, 4}
    assert batch._expert_layout(runner) is allow
    assert kernel.front._padded_pair(up, down) is allow
    if allow:
        up.fragment_words = False
        assert not kernel.front._padded_pair(up, down)
        up.fragment_words = True
        down.fragment_words = False
        assert not kernel.front._padded_pair(up, down)
        down.fragment_words = True
    runner.text.layers[-1].mlp.experts = SimpleNamespace(
        up=object.__new__(exp.Exponents), down=down
    )
    assert not batch._expert_layout(runner)


def test_mixed_graph_proof():
    one = ["p4_up", "w3_down", "w3_up", "p4_down"] * 20
    calls = queue.mixed_calls(50, one * 8)
    assert len(calls) == 402
    assert [v.replace("_tiles_", "_") for v in calls if "_tiles_" in v] == one
    assert sum(x.startswith("mixer_") for x in calls) == 162
    with pytest.raises(ValueError, match="single-request"):
        queue.mixed_calls(50, one * 7)
    with pytest.raises(ValueError, match="single-request"):
        queue.mixed_calls(50, one * 7 + one[::-1])
    for bad in ("w2_up", "p4_down", "up"):
        with pytest.raises(ValueError, match="projection"):
            queue.mixed_calls(50, [bad, *one[1:]] * 8)


@pytest.mark.parametrize(
    "profile,tag", [(queue.micro.PEER, "w3"), (queue.micro.PROFILE, "p4")]
)
def test_uniform_graph_evidence(profile, tag):
    proof = {"panels": dict(queue.PANELS), "calls": queue.expected_calls(profile, {})}
    assert len(proof["calls"]) == 402
    assert proof["calls"].count(tag + "_tiles_up") == 40
    assert proof["calls"].count(tag + "_tiles_down") == 40
    queue.audit_panels(proof, profile, {}, shared=True)
    queue.audit_panels({}, profile, {}, shared=False)
    with pytest.raises(ValueError, match="shared launch"):
        queue.audit_panels(proof, profile, {}, shared=False)
    with pytest.raises(ValueError, match="Ambiguous"):
        queue.audit_panels(proof, queue.MIXED[0], {}, shared=True)
    for key in queue.PANELS:
        prior = proof["panels"][key]
        proof["panels"][key] = int(prior) if prior is True else prior // 2
        with pytest.raises(ValueError, match="launch sequence"):
            queue.audit_panels(proof, profile, {}, shared=True)
        proof["panels"][key] = prior
    proof["calls"].pop()
    with pytest.raises(ValueError, match="launch sequence"):
        queue.audit_panels(proof, profile, {}, shared=True)
