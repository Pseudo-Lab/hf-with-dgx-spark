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
