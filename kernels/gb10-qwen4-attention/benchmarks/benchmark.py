"""Single-query GQA and Rust group selection for a causal prompt."""

import torch
from kernels.benchmark import Benchmark


class Qwen4DecodeAttention(Benchmark):
    bitwise_verification = True
    seed = 741

    @torch.inference_mode()
    def inputs(self, n):
        def samples(*shape):
            return torch.randn(*shape, device=self.device, dtype=torch.bfloat16)

        self.q = samples(1, 16, 1, 256)
        self.k = samples(1, 2, n, 256)
        self.v = samples(1, 2, n, 256)
        self.mask = (torch.arange(n, device=self.device) % 3 == 0).view(1, 1, 1, n)

        if not self.kernel.sdpa.eligible(self.q, self.k, self.v, self.mask):
            raise RuntimeError("The GB10 attention path is unavailable")
        self.benchmark_short()
        ref = self.verify_short()
        if self.out.dtype != ref.dtype or not torch.equal(
            self.out.view(torch.int16), ref.view(torch.int16)
        ):
            raise RuntimeError("BF16 attention mismatch")

    def setup_short(self):
        self.inputs(49)

    def setup_long(self):
        self.inputs(4096)

    @torch.inference_mode()
    def benchmark_short(self):
        self.out = self.kernel.decode_attention(self.q, self.k, self.v, self.mask)

    @torch.inference_mode()
    def verify_short(self):
        return torch.nn.functional.scaled_dot_product_attention(
            self.q.view(1, 2, 8, 256), self.k, self.v, self.mask
        ).reshape_as(self.q)

    benchmark_long = benchmark_short
    verify_long = verify_short


class Qwen4GroupSelection(Benchmark):
    """Unpadded, single-sequence selection and expansion to a causal mask."""

    bitwise_verification = True
    seed = 223

    @torch.inference_mode()
    def setup(self):
        n = 4097
        self.q = torch.randn(1, n, 4, 128, device=self.device, dtype=torch.bfloat16)
        self.k = torch.randn(
            1, (n + 3) // 4, 128, device=self.device, dtype=self.q.dtype
        )
        self.mask = torch.arange(n + 1, device=self.device)[None, :]
        self.q[:, ::37] = 0
        self.k[:, 32:64] = self.k[:, :32]
        self.benchmark_prompt()
        if self.out.dtype != torch.bool or not torch.equal(
            self.out, self.verify_prompt()
        ):
            raise RuntimeError("Qwen 4 causal selection mismatch")

    @torch.inference_mode()
    def benchmark_prompt(self):
        obj = self.kernel.integration.triangle.select(self.q, self.k, self.mask)
        if obj is None:
            raise RuntimeError("Rust causal group selection is unavailable")
        n = self.q.size(1)
        self.out = obj.expand(0, n, n)

    @torch.inference_mode()
    def verify_prompt(self):
        # Only complete groups enter top-k. The last 0..3 tokens are free.
        n, width = self.q.size(1), self.k.size(1)
        dot = self.q.float() @ self.k.float().transpose(-1, -2).unsqueeze(1)
        scores = dot.relu().sum(-2) / 128**0.5
        counts = self.mask[:, 1:, None]
        groups = torch.arange(width, device=self.device)
        done = groups < counts // 4
        chosen = scores.masked_fill(~done, -torch.inf).topk(512).indices
        keep = torch.zeros_like(done).scatter_(-1, chosen, True)
        visible = (keep & done) | (groups == counts // 4)
        expanded = visible.repeat_interleave(4, dim=-1)[..., :n]
        return (expanded & (torch.arange(n, device=self.device) < counts))[:, None]
