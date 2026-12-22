"""Run the unchanged and corrected GB10 kernels against the same independent SDPA."""

import hashlib
import importlib
import json
import sys

import torch
from kernels.benchmark import Benchmark


def digest(t):
    return hashlib.sha256(t.contiguous().view(torch.uint8).cpu().numpy()).hexdigest()


class MaskedZero(Benchmark):
    seed = 391
    bitwise_verification = True
    cuda_graph = True

    @torch.inference_mode()
    def setup(self):
        n = 2176
        gen = torch.Generator(device=self.device).manual_seed(self.seed)
        q, k, v = (
            torch.randn(
                (1, n, h, 256), device=self.device, generator=gen, dtype=torch.bfloat16
            ).transpose(1, 2)
            for h in (16, 2, 2)
        )
        v[..., ::2] *= 2.0**-132
        v[..., 1::2] *= 2.0**-126
        mask = torch.randint(
            -(2**31),
            2**31,
            (n, n // 128),
            device=self.device,
            dtype=torch.int32,
            generator=gen,
        )
        mask[:, 0] |= 1
        p = self.kernel.integration.prompt
        selection = p.membership.Membership(mask)
        passage = importlib.import_module(".passage", self.kernel.__name__)
        if not passage.eligible(q, k, v, selection):
            raise RuntimeError("QSA backend or mask unavailable")
        self.fn = p._get("attend", q)
        if self.fn is None:
            raise RuntimeError("QSA unavailable")
        self.inputs = q, k, v, mask
        self.expected = torch.nn.functional.scaled_dot_product_attention(
            q,
            k.repeat_interleave(8, 1),
            v.repeat_interleave(8, 1),
            selection.expand(0, n, n),
            scale=0.0625,
        ).transpose(1, 2)
        self.benchmark_masked()
        want = self.expected.view(torch.int16)
        actual = self.out.view(torch.int16)
        diff = want != actual
        if (diff & ((want != 0) | (actual != -32768))).any():
            raise RuntimeError("Unexpected sign or value difference")
        if diff[:, -128:].any():
            raise RuntimeError("The final live tile changed")
        record = {
            "input": [digest(z) for z in self.inputs],
            "reference": digest(self.expected),
            "measured": digest(self.out),
            "mismatch": int(diff.sum()),
            "elements": actual.numel(),
            "trailing_negative_zero": int((want[:, -128:] == -32768).sum()),
        }
        self.params = {"size": n, "mismatch": record["mismatch"]}
        print(
            "MASKED_ZERO " + json.dumps(record, sort_keys=True),
            file=sys.stderr,
            flush=True,
        )

    @torch.inference_mode()
    def benchmark_masked(self):
        self.out = self.kernel.integration.prompt._attend(self.fn, *self.inputs)

    def verify_masked(self):
        # This is a comparison diagnostic. No timings for the saved reference
        # are compared with real inference or reported as a speed advantage.
        return self.expected
