"""Measure whether Hugging Face Kernels detects a real BF16 underflow error.

The reference is built before the timed call. No timings are reported here.
"""

import hashlib
import importlib
import itertools
import json
import os
import sys

import torch
from kernels.benchmark import Benchmark


def digest(t):
    return hashlib.sha256(t.contiguous().view(torch.uint8).cpu().numpy()).hexdigest()


class Underflow(Benchmark):
    seed = 627
    bitwise_verification = os.environ.get("KREW_CHECK_BITS") == "1"

    @torch.inference_mode()
    def setup(self):
        mod = importlib.import_module(".gate_kv", self.kernel.__name__)
        dev = torch.device(self.device)
        if dev.index is None:
            dev = torch.device(dev.type, torch.cuda.current_device())
        x = torch.zeros((16, 2048), device=dev, dtype=torch.bfloat16)
        cols = torch.arange(0, 128, 32, device=dev)
        x[:, cols] = x.new_tensor([2**-133, -(2**-133), 2**-132, -(2**-132)] * 4)[
            :, None
        ]
        self.x = x
        binding = mod.qualify(dev)
        self.tables = []
        refs = []
        inputs = [digest(x)]
        for n in (1152, 1664):
            w = x.new_zeros((n, 2048))
            values = list(itertools.permutations([2**-16, 2**-17, 0.5, -(2**-16)]))
            w[:, cols] = x.new_tensor(values).repeat((n + 23) // 24, 1)[:n]
            inputs.append(digest(w))
            self.tables.append(mod.Rows(w, binding))
            pieces = w.split((512, 512, n - 1024))
            ref = torch.cat(
                [
                    torch.cat([torch.nn.functional.linear(r, p) for p in pieces], dim=1)
                    for r in x.split(1)
                ]
            )
            refs.append(torch.cat([ref[:1], ref]))
        self.ref = torch.cat(refs, dim=1)
        self.benchmark_projection()
        want = self.ref.view(torch.int16)
        got = self.out.view(torch.int16)
        diff = want != got
        counts = [
            [int(d[:1].sum()), int(d[1:].sum())]
            for d in diff.split((1152, 1664), dim=1)
        ]
        record = {
            "inputs": inputs,
            "reference": digest(self.ref),
            "actual": digest(self.out),
            "elements": got.numel(),
            "changed": counts,
            "bits": self.bitwise_verification,
        }
        print(
            "KREW_PROJECTION " + json.dumps(record, sort_keys=True),
            file=sys.stderr,
            flush=True,
        )

    @torch.inference_mode()
    def benchmark_projection(self):
        # Include the multi-row path as a control and keep the outputs alive.
        cols = []
        for table in self.tables:
            pair = [
                torch.cat(table.project(x, None), dim=1) for x in (self.x[:1], self.x)
            ]
            cols.append(torch.cat(pair))
        self.out = torch.cat(cols, dim=1)

    def verify_projection(self):
        return self.ref
