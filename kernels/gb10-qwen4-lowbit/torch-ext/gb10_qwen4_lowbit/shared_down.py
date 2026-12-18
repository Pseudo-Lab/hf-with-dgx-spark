"""Use the same per-row FP32 FMA order for every shared expert down projection."""

import itertools

import torch

WIDTHS = (1, 2, 4, 8, 16)
NAMES = tuple(f"shared_down_d{d}" for d in WIDTHS)


def valid(t, device, shape):
    return (
        type(t) in (torch.Tensor, torch.nn.Parameter)
        and t.shape == shape
        and t.device == device
        and t.layout == torch.strided
        and t.dtype == torch.bfloat16
        and t.is_contiguous()
        and not t.is_neg()
        and t.data_ptr() % 16 == 0
    )


def project(binding, x, w):
    if not (
        x.is_cuda
        and x.device.index == torch.cuda.current_device()
        and x.ndim == 2
        and 1 <= x.size(0) <= 16
        and valid(x, x.device, (x.size(0), 512))
        and valid(w, x.device, (2048, 512))
    ):
        raise ValueError("Expected aligned GB10 BF16 shared expert inputs")
    n = x.size(0)
    width = next(d for d in WIDTHS if n <= d)
    if n < width:
        x = torch.nn.functional.pad(x, (0, 0, 0, width - n))
    _, functions, launch = binding
    out = x.new_empty((width, 2048))
    launch(functions[f"shared_down_d{width}"], 512, 64, x, w, out)
    return out[:n]


def check(binding, device, gen):
    # Once per CUDA context, outside all graph captures. Include adjacent
    # products whose exact sums lie on opposite sides of the BF16 midpoint.
    x = torch.randn((16, 512), device=device, dtype=torch.bfloat16, generator=gen)
    w = torch.randn((2048, 512), device=device, dtype=torch.bfloat16, generator=gen)
    x[:4].zero_()
    x[:4, :4] = x.new_tensor([2**-133, -(2**-133), 2**-132, -(2**-132)])[:, None]
    w[:24].zero_()
    w[:24, :4] = w.new_tensor(
        list(itertools.permutations((2**-16, 2**-17, 0.5, -(2**-16))))
    )
    ref = torch.cat([torch.nn.functional.linear(row, w) for row in x.split(1)])
    for n in (*WIDTHS, 13):
        y = project(binding, x[:n], w)
        if not torch.equal(y.view(torch.int16), ref[:n].view(torch.int16)):
            raise RuntimeError("Shared expert FMA changed BF16 results")
