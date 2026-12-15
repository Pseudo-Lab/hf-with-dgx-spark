"""Compare a packed proposal scan with the uncompressed W1A8 calculation."""

import torch
from kernels.benchmark import Benchmark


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


class DraftSearch(Benchmark):
    seed = 741

    def setup_binary(self):
        self.w = torch.randn(32768, 2048, device=self.device, dtype=torch.bfloat16)
        self.x = torch.randn(1, 2048, device=self.device, dtype=torch.bfloat16)
        self.search = self.kernel.BinaryDraft(self.w)

    @torch.inference_mode()
    def benchmark_binary(self):
        self.out = self.search(self.x)

    @torch.inference_mode()
    def verify_binary(self):
        y = expected(self.x, self.w, 256)
        if not torch.equal(y.view(torch.int16), self.out.view(torch.int16)):
            raise RuntimeError("Binary retrieval differs from W1A8 reference")
        return y
