"""Compare the GB10 proposal kernels with their unfolded group calculations."""

import torch
from kernels.benchmark import Benchmark


def expected(x, signs, magnitudes, group):
    m = signs.size(0)
    chunks = 2048 // group
    activation = x.float().reshape(-1, chunks, group)
    step = (activation.abs().amax(-1) / 127).clamp_min(1e-12)
    q = (activation.abs() / step[..., None] + 0.5).floor().clamp_max(
        127
    ) * activation.sign()
    # These dot products only use integers from [-127, 127]. Even the
    # largest absolute partial sum is below 2**15 and exactly representable.
    dot = torch.bmm(q.transpose(0, 1), signs.permute(1, 2, 0))
    total = step.new_zeros((len(activation), m))
    for j in range(chunks):
        total += dot[j] * (step[:, j, None] * magnitudes[:, j])
    return total.bfloat16()


class DraftSearch(Benchmark):
    bitwise_verification = True
    seed = 741

    def _check(self, run, reference_fn):
        run()
        ref = reference_fn()
        if self.out.dtype != ref.dtype or not torch.equal(
            ref.view(torch.int16), self.out.view(torch.int16)
        ):
            raise RuntimeError("Packed draft output differs from the integer reference")

    def setup_binary(self):
        self.w = torch.randn(32768, 2048, device=self.device, dtype=torch.bfloat16)
        self.x = torch.randn(1, 2048, device=self.device, dtype=torch.bfloat16)
        self.search = self.kernel.BinaryDraft(self.w)
        grouped = self.w.view(len(self.w), 8, 256)
        self.magnitudes = grouped.float().abs().mean(2)
        self.signs = (grouped >= 0).float() * 2 - 1
        self._check(self.benchmark_binary, self.verify_binary)

    @torch.inference_mode()
    def benchmark_binary(self):
        self.out = self.search(self.x)

    @torch.inference_mode()
    def verify_binary(self):
        return expected(self.x, self.signs, self.magnitudes, 256)

    def _blocks(self, n, k, bits):
        self.w = torch.randn(n, k, device=self.device, dtype=torch.bfloat16)
        self.x = torch.randn(8, k, device=self.device, dtype=torch.bfloat16)
        self.op = self.kernel.prepare_block_linear(self.w, bits=bits)
        self.codes, self.steps = codes(self.w, (1 << (bits - 1)) - 1)

    def setup_w4_gate_up(self):
        self._blocks(12288, 2048, 4)
        self._check(self.benchmark_w4_gate_up, self.verify_w4_gate_up)

    @torch.inference_mode()
    def benchmark_w4_gate_up(self):
        self.out = self.op(self.x)

    @torch.inference_mode()
    def verify_w4_gate_up(self):
        return reference(self, 4)

    def setup_w8_down(self):
        self._blocks(2048, 6144, 8)
        self._check(self.benchmark_w8_down, self.verify_w8_down)

    @torch.inference_mode()
    def benchmark_w8_down(self):
        self.out = self.op(self.x)

    @torch.inference_mode()
    def verify_w8_down(self):
        return reference(self, 8)

    def setup_mtp_q(self):
        w = torch.randn(8192, 2048, device=self.device, dtype=torch.bfloat16)
        self.x = torch.randn(1, 2048, device=self.device, dtype=torch.bfloat16)
        self.op = self.kernel.prepare_mtp_projection(w, bits=8)
        self.codes, self.steps = codes(w, 127)
        self._check(self.benchmark_mtp_q, self.verify_mtp_q)

    @torch.inference_mode()
    def benchmark_mtp_q(self):
        self.out = self.op(self.x)

    @torch.inference_mode()
    def verify_mtp_q(self):
        return reference(self, 4)


def codes(x, maximum):
    rows = x.float().view(len(x), -1, 128)
    step = (rows.abs().amax(-1) / maximum).clamp_min(1e-12)
    v = (rows.abs() / step.unsqueeze(-1) + 0.5).floor().clamp_max(maximum)
    return rows.sign() * v, step


def reference(case, warps):
    # Time and verify the grouped formula. The unpacked weight codes and
    # scales are prepared once. The activations are quantized per call.
    a, scale = codes(case.x, 127)
    inner = torch.bmm(a.movedim(1, 0), case.codes.permute(1, 2, 0))
    v = inner * (scale.T[:, :, None] * case.steps.T[:, None, :])
    pieces = torch.zeros_like(v[:warps])
    for start in range(0, len(v), warps):
        pieces += v[start : start + warps]
    total = torch.zeros_like(pieces[0])
    for part in pieces:
        total += part
    return total.bfloat16()
