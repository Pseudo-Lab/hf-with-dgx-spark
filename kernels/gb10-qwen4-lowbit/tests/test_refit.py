"""Keep the W3 path, both distortion measures and the original buffers."""

from importlib import import_module

import pytest
import torch

import evidence
import plans


def sample(api, shape=(3, 32, 512), device="cpu"):
    generator = torch.Generator(device=device).manual_seed(161)
    n, _m, k = shape
    w = api.trellis.Expert(shape, 3, 128, device, cyclic=True)
    w.low.random_(-32768, 32768, generator=generator)
    w.high.random_(-32768, 32768, generator=generator)
    w.scale.uniform_(-0.19, 0.19, generator=generator)
    w.column.uniform_(0.4, 1.6, generator=generator)
    p = torch.rand((n, k), generator=generator, device=device) + 0.25
    x = w.reference().float()
    x = (
        x * (0.94 + 0.08 * torch.rand((n, 1, k), device=device, generator=generator))
    ).bfloat16()
    return x, p, w


def check(api, same, x, p, w):
    snapshot = {k: a.clone() for k, a in w.state_dict().items()}
    fit = api.refit_w3(x, p, w)
    again = api.refit_w3(x, p, w)
    assert w.nbytes == fit.nbytes
    for k, v in fit.state_dict().items():
        same(v, again.state_dict()[k])
        same(snapshot[k], w.state_dict()[k])
        assert v.data_ptr() != w.state_dict()[k].data_ptr()
        if k in ("low", "high"):
            same(v, snapshot[k])
        else:
            assert torch.isfinite(v).all() and not torch.equal(v, snapshot[k])
    y = w.reference().double() - x.double()
    z = fit.reference().double() - x.double()
    for a in (1, p[:, None].double()):
        assert ((z * a).square().sum((1, 2)) < (y * a).square().sum((1, 2))).all()
    return fit


def test_control():
    before, old = plans.layout("ring-mid", evidence.OUT)
    options, new = plans.layout("refit-w3", evidence.OUT)
    assert options == dict(before, fit_pairs=True)
    assert old == new


@pytest.mark.parametrize("k", [512, 2048])
def test_cpu_refit(kernel, same, k):
    check(kernel, same, *sample(kernel, (2, 16, k)))


def test_reject_if_one_expert_regresses(kernel):
    x, p, w = sample(kernel)
    x = w.reference()
    x[0] = (x[0].float() * 2).bfloat16()
    other = sample(kernel)[2]
    other.scale[0] *= 2
    assert kernel.refit._improved(x, p, w, other, [slice(0, 3)])
    # Lower total error can hide a regression in expert two.
    other.scale[1, 0, 0] *= 0.5
    assert not kernel.refit._improved(x, p, w, other, [slice(0, 3)])


def test_refit_zero_and_identity(kernel, same):
    _, p, w = sample(kernel)
    for i in (0, 1):
        if i:
            w.scale.zero_()
        x = w.reference()
        trial = kernel.refit_w3(x, p, w)
        for k, v in w.state_dict().items():
            same(v, trial.state_dict()[k])


@pytest.mark.parametrize(
    "fault",
    [
        "contiguous",
        "neg",
        "dtype",
        "nan",
        "inf",
        "zero",
        "fragment",
        "linear",
        "gain",
        "w2",
        "misaligned",
    ],
)
def test_reject(kernel, fault):
    x, p, w = sample(kernel)
    if fault == "contiguous":
        x = x.transpose(1, 2).contiguous().transpose(1, 2)
    elif fault == "neg":
        x = x._neg_view()
    elif fault == "dtype":
        x = x.float()
    elif fault == "nan":
        x[1, 0, 0] = float("nan")
    elif fault == "inf":
        w.bias[8, 0] = float("inf")
    elif fault == "zero":
        w.column[0, 12] = 0
    elif fault == "fragment":
        w.fragment_words = True
    elif fault == "linear":
        w.cyclic = False
    elif fault == "gain":
        p[0, 511] = 17
    elif fault == "misaligned":
        w.column = torch.ones(w.column.numel() + 1, dtype=torch.float16)[1:].view_as(
            w.column
        )
    else:
        w = kernel.trellis.Expert(w.shape, 2, 128, "cpu", cyclic=True)
    with pytest.raises(ValueError):
        kernel.refit_w3(x, p, w)


@pytest.mark.parametrize("m,k", [(1024, 2048), (2048, 512)])
def test_cuda_rust_and_triton(gb10, same, m, k):
    api = gb10
    fit = check(api, same, *sample(api, (2, m, k), "cuda"))
    target = fit.reference()
    same(api.kernels.unpack(fit), target)
    rust = import_module(api.__name__ + ".w3")
    rust.transform(fit)
    same(rust.audit_weights(fit), target)
    with pytest.raises(ValueError):
        api.refit_w3(target, fit.column.float(), fit)
