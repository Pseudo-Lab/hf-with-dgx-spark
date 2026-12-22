"""Compare the GB10 proposal kernels with their unfolded group calculations."""

from typing import ClassVar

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


class DFluxOutput(Benchmark):
    """Eight parallel positions through the 4,096-column attention output."""

    seed = 22731
    cuda_graph = True
    bitwise_verification = True

    @torch.inference_mode()
    def _setup(self, bits):
        self.params = {"positions": 8, "k": 4096, "n": 2048, "bits": bits}
        w = torch.randn(2048, 4096, dtype=torch.bfloat16, device=self.device)
        self.x = w.new_empty(8, 4096).normal_()
        self.x[0].zero_()
        # Exercise the pinned half-step rounding and the zero-scale floor.
        self.x[1].fill_(9)
        self.x[1, ::2] = -4.5
        w[0].zero_()
        self.op = self.kernel.prepare_block_linear(w, bits=bits)
        self.codes, self.steps = codes(w, 2 ** (bits - 1) - 1)
        if not _same_storage_bits(self._run(), self._unpacked()):
            raise RuntimeError("DFlux output differs from the grouped integer product")

    def setup_w4(self):
        self._setup(4)

    def setup_w8(self):
        self._setup(8)

    @torch.inference_mode()
    def _run(self):
        self.out = self.op(self.x)
        return self.out

    @torch.inference_mode()
    def _unpacked(self):
        return reference(self, 8)

    benchmark_w4 = benchmark_w8 = _run
    verify_w4 = verify_w8 = _unpacked


class Shortlist(Benchmark):
    """Compare pinned CUDA topk on a complete draft score row, including its order."""

    seed = 32744
    cuda_graph = True
    bitwise_verification = True

    @torch.inference_mode()
    def _setup(self, rows, phase):
        self.params = {"rows": rows, "phase": phase, "k": 128}
        self.phase = phase
        # Match the row counts of the full and four compact proposal tables.
        # Synthetic inputs only. No tokenizer or checkpoint is required.
        w = torch.randn(rows, 2048, device=self.device, dtype=torch.bfloat16)
        self.x = torch.randn(1, 2048, device=self.device, dtype=torch.bfloat16)
        self.candidate = self.kernel.BinaryDraft(w, single_row=True)
        self.mask = torch.tensor([rows - 68, rows - 62], device=self.device)
        if phase in ("projection", "path"):
            self.control = self.kernel.BinaryDraft(w)
        else:
            self.scores = torch.randn(1, rows, device=self.device, dtype=torch.bfloat16)
            if phase == "tie":
                self.scores.fill_(-torch.inf)
                self.scores[0, -257:] = 1
            elif phase == "nan":
                self.scores[0, :127] = torch.nan
                self.scores[0, -3:] = torch.inf
            elif phase == "zero":
                self.scores.fill_(-0.0)
                self.scores[0, -64:] = 0.0
        self._candidate()
        ref = self._control()
        if not _same_storage_bits(self.out, ref):
            raise RuntimeError("BF16 scores or ordered INT64 indices changed")

    @torch.inference_mode()
    def _candidate(self):
        if self.phase == "projection":
            self.out = self.candidate(self.x)
        elif self.phase == "path":
            scores = self.candidate(self.x).index_fill_(1, self.mask, -torch.inf)
            self.out = self.candidate.select128(scores)
        else:
            self.out = self.candidate.select128(self.scores)

    @torch.inference_mode()
    def _control(self):
        if self.phase == "projection":
            return self.control(self.x)
        if self.phase == "path":
            scores = self.control(self.x).index_fill_(1, self.mask, -torch.inf)
        else:
            scores = self.scores
        return scores.topk(128, dim=-1, sorted=False).indices


def _same_storage_bits(result, reference):
    return (
        result.shape == reference.shape
        and result.dtype == reference.dtype
        and result.device == reference.device
        and torch.equal(
            result.contiguous().view(torch.uint8),
            reference.contiguous().view(torch.uint8),
        )
    )


def _workload(rows, phase):
    def setup(self):
        self._setup(rows, phase)

    name = f"{phase}_{rows}"
    setattr(Shortlist, "setup_" + name, setup)
    setattr(Shortlist, "benchmark_" + name, Shortlist._candidate)
    setattr(Shortlist, "verify_" + name, Shortlist._control)


for size in (15296, 23488, 39840, 72480, 248320):
    for part in ("projection", "select", "path"):
        _workload(size, part)
for corner in ("tie", "nan", "zero"):
    _workload(248320, corner)


class DraftCohort(Benchmark):
    """The same W8A8 Q/O and W4A8 routed MTP projections across 4 or 8 slots."""

    seed = 14495
    cuda_graph = True
    bitwise_verification = True
    # output columns, input columns, bits, reduction partials
    shapes: ClassVar = {
        "q": (8192, 2048, 8, 4),
        "o": (2048, 4096, 8, 8),
        "up": (1024, 2048, 4, 4),
        "down": (2048, 512, 4, 2),
    }

    @torch.inference_mode()
    def _setup(self, kind, slots, shared, repeated):
        op = kind.split("_")[0]
        n, k, bits, self.partials = self.shapes[op]
        routed = op in ("up", "down")
        self.params = {
            "operation": op,
            "slots": slots,
            "k": k,
            "n": n,
            "bits": bits,
            "routes": (8 if repeated else slots * 8) if routed else 0,
            "shared": shared,
        }
        self.slots = slots
        self.shared = shared
        self.ids = None
        size = (n, k)
        if routed:
            size = (256, n, k)
            ids = (torch.arange(slots * 8, device=self.device) * 37 + 255) % 256
            self.ids = ids.view(slots, 8)
            if repeated:
                self.ids = self.ids[:1].repeat(slots, 1)
        # Use the same deterministic problem for both sides even if a runner
        # executes many workload methods on the same Python instance.
        gen = torch.Generator(device=self.device).manual_seed(self.seed)
        self.w = torch.randn(
            size, dtype=torch.bfloat16, device=self.device, generator=gen
        )
        self.w[..., 0, :].zero_()
        self.w[..., 1, ::2] = -9
        self.w[..., 1, 1::2] = 4.5
        rows = slots * (8 if op == "down" else 1)
        self.x = self.w.new_empty((rows, k)).normal_(generator=gen)
        self.x[0, :128].fill_(-0.0)
        self.x[1, 128:256].fill_(3.5)
        self.x[1, 128] = -7
        self.projection = self.kernel.prepare_mtp_projection(self.w, bits=bits)
        if not _same_storage_bits(self._run(), self._reference()):
            raise RuntimeError("Different batched MTP arithmetic or route order")

    @torch.inference_mode()
    def _run(self):
        if self.shared:
            if self.ids is None:
                self.out = self.projection.project_batch(self.x)
            else:
                self.out = self.projection.project_routes(self.x, self.ids)
        else:
            routes = self.ids if self.ids is not None else (None,) * self.slots
            self.out = torch.cat(
                [
                    self.projection(x, ids)
                    for x, ids in zip(self.x.chunk(self.slots), routes, strict=True)
                ]
            )
        return self.out

    @torch.inference_mode()
    def _reference(self):
        # Unpacked per-K128 oracle. Integer products and the sum of each
        # group are exactly representable in float32. Scale multiplication,
        # accumulation by warp and the final fold retain the target order.
        w = self.w
        x = self.x
        if self.ids is not None:
            w = w.index_select(0, self.ids.flatten())
            if x.size(0) == self.slots:
                x = x.repeat_interleave(8, dim=0)
        a, sa = codes(x, 127)
        b, sb = codes(w.flatten(0, -2), 2 ** (self.params["bits"] - 1) - 1)
        b = b.view(*w.shape[:-1], -1, 128)
        sb = sb.view(*w.shape[:-1], -1)
        grouped = (a[:, None] * b).sum(-1) * (sa[:, None] * sb)
        acc = torch.zeros_like(grouped[..., : self.partials])
        for block in grouped.split(self.partials, -1):
            acc.add_(block)
        out = torch.zeros_like(acc[..., 0])
        for part in acc.unbind(-1):
            out.add_(part)
        return out.bfloat16()


def _cohort(kind, slots, shared):
    def setup(self):
        self._setup(kind, slots, shared, kind.endswith("_repeat"))

    name = f"{kind}{slots}" + ("_shared" if shared else "")
    setattr(DraftCohort, "setup_" + name, setup)
    setattr(DraftCohort, "benchmark_" + name, DraftCohort._run)
    setattr(DraftCohort, "verify_" + name, DraftCohort._reference)


for projection in ("q", "o", "up", "down", "up_repeat", "down_repeat"):
    for count in (4, 8):
        for fused in (False, True):
            _cohort(projection, count, fused)
