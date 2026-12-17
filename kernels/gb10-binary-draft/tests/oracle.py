"""Independent W1A8 oracle, for tests and standalone HF benchmarking only."""

import torch


def expected(x, weight, group):
    m = weight.size(0)
    chunks = 2048 // group
    activation = x.float().reshape(-1, chunks, group)
    step = (activation.abs().amax(-1) / 127).clamp_min(1e-12)
    q = (activation.abs() / step[..., None] + 0.5).floor().clamp_max(
        127
    ) * activation.sign()
    magnitudes = weight.float().abs().view(m, chunks, group).mean(2)
    signs = (weight.view(m, chunks, group) >= 0).float() * 2 - 1
    # These dot products only use integers from [-127, 127]. Even the
    # largest absolute partial sum is below 2**15 and exactly representable.
    dot = torch.bmm(q.transpose(0, 1), signs.permute(1, 2, 0))
    total = step.new_zeros((len(activation), m))
    for j in range(chunks):
        total += dot[j] * (step[:, j, None] * magnitudes[:, j])
    return total.bfloat16()


def cut_reference(row):
    # CPU integer keys with the ordering of the pinned CUDA BF16 radix path.
    bits = row.cpu().view(torch.int16).int().flatten() & 65535
    order = bits ^ torch.where(bits >= 32768, 65535, 32768)
    order[bits & 32767 > 32640] = 65535
    pivot = torch.sort(order, descending=True).values[127]
    winners = (order > pivot).nonzero().flatten()
    ties = (order == pivot).nonzero().flatten()
    return torch.cat((winners, ties))[:128].view(1, 128)


def cut_cases(m):
    g = torch.Generator().manual_seed(875)
    for _ in range(5):
        yield torch.randn(1, m, dtype=torch.bfloat16, generator=g)
    yield torch.arange(m).short().view(torch.bfloat16).view(1, m)
    x = torch.full((1, m), -torch.inf, dtype=torch.bfloat16)
    yield x
    for n in (1, 63, 127, 128, 129, 1024):
        y = x.clone()
        y[0, -n:] = 1
        yield y
        y = torch.zeros_like(x)
        y[0, :n] = torch.nan
        y[0, n::2] = -0.0
        yield y
    x = torch.full_like(x, -0.0)
    x[0, -30:] = 0.0
    x[0, 31:59] = 1.0
    yield x
    # Smallest positive, infinities, subnormals and noncanonical NaNs.
    yield (
        torch.tensor([0, 1, 0x7F80, 0xFF80, 0xFF81, 0x7FFF, 0x8001, 0x8000])
        .short()
        .repeat(m // 8)
        .view(torch.bfloat16)
        .reshape(1, m)
    )
    x = torch.ones_like(x)
    x[0, 34:160] = 3.0
    x[0, -1] = torch.inf
    yield x

    yield torch.zeros_like(x)
    yield torch.ones_like(x)
    for bits in (0x3C00, 0x3E00, 0x3F00, 0x4100, 0xC100, 0xFD00):
        yield (
            (torch.randint(0, 256, (1, m), dtype=torch.int32, generator=g) + bits)
            .short()
            .view(torch.bfloat16)
        )
    for n in (32, 255):
        x = torch.full_like(x, -torch.inf)
        x[0, -n:] = 1.0
        yield x
