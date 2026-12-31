"""GB10 projections and greedy selection on synthetic Qwen4-shaped inputs."""

import importlib
from typing import ClassVar

import torch
import torch.nn.functional as F
from kernels.benchmark import Benchmark


class RoutedProjection(Benchmark):
    bitwise_verification = True
    seed = 919

    @torch.inference_mode()
    def inputs(self, bits):
        def random(*shape):
            return torch.randn(*shape, device=self.device, dtype=torch.bfloat16)

        raw = random(8, 1024, 2048)
        self.labels = torch.arange(7, -1, -1, device=self.device)
        self.x = random(1, 2048)
        self.w = (
            self.kernel.lossless.encode(raw)
            if bits == 12
            else self.kernel.pack(raw, bits, group=64, compact=True)
        )
        self.ref = (raw if bits == 12 else self.w.reference())[self.labels]

        self._check(self.benchmark_lossless)

    def _check(self, run):
        run()
        _check_projection(self.out, self.verify_lossless())

    @torch.inference_mode()
    def setup_rust_exponents(self):
        # A full table uses the same no-host-read route as the real model.
        # Avoid the high exact-zero frequency of randn(dtype=bfloat16).
        raw = torch.randn(256, 1024, 2048, device=self.device).mul_(0.015625).bfloat16()
        self.x = torch.randn(1, 2048, device=self.device, dtype=raw.dtype)
        self.labels = torch.arange(7, -1, -1, device=self.device)
        binding = self.kernel.front.qualify(raw.device)
        if binding is None:
            raise RuntimeError("GB10 PTX unavailable")
        exponent = importlib.import_module(self.kernel.__name__ + ".exponent")
        self.w = exponent.Exponents(raw, binding)
        self.ref = raw[self.labels]
        self._check(self.benchmark_rust_exponents)

    @torch.inference_mode()
    def benchmark_rust_exponents(self):
        self.out = self.w.project(self.x, self.labels)

    def setup_lossless(self):
        self.inputs(12)

    def setup_w3(self):
        self.inputs(3)

    def setup_w4(self):
        self.inputs(4)

    @torch.inference_mode()
    def benchmark_lossless(self):
        self.out = self.kernel.kernels.project(self.x, self.w, self.labels)

    @torch.inference_mode()
    def verify_lossless(self):
        return torch.bmm(self.ref, self.x.expand(8, -1).unsqueeze(2)).squeeze(2)

    benchmark_w3 = benchmark_w4 = benchmark_lossless
    verify_w3 = verify_w4 = verify_rust_exponents = verify_lossless


def _linear(x, weight):
    # Match one-token cuBLAS, even in the 16-request case.
    return torch.cat([F.linear(t, weight) for t in x.split(1)])


def _check_projection(got, reference):
    if (
        got.shape != reference.shape
        or got.dtype != torch.bfloat16
        or reference.dtype != got.dtype
        or not torch.equal(got.view(torch.int16), reference.view(torch.int16))
    ):
        raise RuntimeError("BF16 projection mismatch")


class LinearAttention(Benchmark):
    bitwise_verification = True
    seed = 741

    @torch.inference_mode()
    def _setup(self, width):
        mod = importlib.import_module(self.kernel.__name__ + ".qkv")
        self.x = torch.randn(width, 2048, dtype=torch.bfloat16, device=self.device)
        raw = torch.randn(mod.QKV.shape, device=self.device).mul_(0.03125).bfloat16()
        raw[:, 0].zero_()
        raw[0, 2, 17::128] *= 2**18
        self.ref = raw.view(-1, 2048)
        self.weights = mod.QKV(raw, mod.qualify(raw.device))
        self.benchmark_qkv3()
        _check_projection(self.out, self.verify_qkv3())

    def setup_qkv3(self):
        self._setup(3)

    def setup_qkv16(self):
        self._setup(16)

    @torch.inference_mode()
    def benchmark_qkv3(self):
        self.out = self.weights.linear(self.x)

    @torch.inference_mode()
    def verify_qkv3(self):
        return _linear(self.x, self.ref)

    benchmark_qkv16 = benchmark_qkv3
    verify_qkv16 = verify_qkv3


class AttentionProjection(Benchmark):
    """Synthetic BF16 checks for joint inputs and 4096-column outputs."""

    bitwise_verification = True
    seed = 745
    cuda_graph = True

    @torch.inference_mode()
    def _setup(self, width, kind, *, vectorized=False):
        self.ops = importlib.import_module(self.kernel.__name__ + ".qkv")
        shape = self.ops.EXTRA[kind]
        k = shape[-1]
        self.x = torch.randn(width, k, device=self.device, dtype=torch.bfloat16)
        binding = self.ops.qualify(
            self.x.device, projections=True, vectorized=vectorized
        )

        def weight(dims, layout):
            source = torch.randn(dims, device=self.device).mul_(0.03125).bfloat16()
            source[:, 0].zero_()
            source[0, 1, 5::128] *= 2**18
            packed = layout(source, binding, vectorized=vectorized)
            if packed.tiles.vectorized is not vectorized:
                raise RuntimeError("Incorrect attention layout")
            return packed, source.view(-1, k)

        self.w, self.ref = weight(shape, self.ops.Projection)
        if kind == "in_proj_z":
            self.qkv, self.ref_qkv = weight(self.ops.QKV.shape, self.ops.QKV)
            self.benchmark_joint3()
            _check_projection(self.out, self.verify_joint3())
        else:
            self.benchmark_query3()
            _check_projection(self.out, self.verify_query3())

    def setup_panel_joint17(self):
        self._setup(17, "in_proj_z")

    def setup_panel_joint32(self):
        self._setup(32, "in_proj_z")

    def setup_panel_query17(self):
        self._setup(17, "q_proj")

    def setup_panel_query32(self):
        self._setup(32, "q_proj")

    def setup_joint3(self):
        self._setup(3, "in_proj_z")

    def setup_joint7(self):
        self._setup(7, "in_proj_z")

    def setup_joint16(self):
        self._setup(16, "in_proj_z")

    def setup_query3(self):
        self._setup(3, "q_proj")

    def setup_output1(self):
        self._setup(1, "out_proj")

    def setup_output8(self):
        self._setup(8, "out_proj")

    def setup_vector_joint2(self):
        self._setup(2, "in_proj_z", vectorized=True)

    def setup_vector_joint7(self):
        self._setup(7, "in_proj_z", vectorized=True)

    def setup_vector_joint16(self):
        self._setup(16, "in_proj_z", vectorized=True)

    def setup_vector_query3(self):
        self._setup(3, "q_proj", vectorized=True)

    def setup_vector_output1(self):
        self._setup(1, "out_proj", vectorized=True)

    def setup_vector_output8(self):
        self._setup(8, "o_proj", vectorized=True)

    @torch.inference_mode()
    def benchmark_joint3(self):
        # The CLI verifies one tensor. Include the copy on both sides.
        op = self.ops.panel if len(self.x) > 16 else self.ops.joint
        self.out = torch.cat(op(self.x, self.qkv, self.w), dim=-1)

    @torch.inference_mode()
    def verify_joint3(self):
        return torch.cat(
            (_linear(self.x, self.ref_qkv), _linear(self.x, self.ref)), dim=-1
        )

    @torch.inference_mode()
    def benchmark_query3(self):
        if len(self.x) > 16:
            (self.out,) = self.ops.panel(self.x, self.w)
        else:
            self.out = self.w.linear(self.x)

    @torch.inference_mode()
    def verify_query3(self):
        return _linear(self.x, self.ref)

    benchmark_panel_joint17 = benchmark_panel_joint32 = benchmark_joint3
    verify_panel_joint17 = verify_panel_joint32 = verify_joint3
    benchmark_panel_query17 = benchmark_panel_query32 = benchmark_query3
    verify_panel_query17 = verify_panel_query32 = verify_query3
    benchmark_joint7 = benchmark_joint16 = benchmark_joint3
    verify_joint7 = verify_joint16 = verify_joint3
    benchmark_output1 = benchmark_output8 = benchmark_query3
    verify_output1 = verify_output8 = verify_query3
    benchmark_vector_joint2 = benchmark_vector_joint7 = benchmark_vector_joint16 = (
        benchmark_joint3
    )
    verify_vector_joint2 = verify_vector_joint7 = verify_vector_joint16 = verify_joint3
    benchmark_vector_output1 = benchmark_vector_output8 = benchmark_vector_query3 = (
        benchmark_query3
    )
    verify_vector_output1 = verify_vector_output8 = verify_vector_query3 = verify_query3


class PairedExperts(Benchmark):
    """Seven rows, with both shared and private expert assignments."""

    bitwise_verification = True
    seed = 917

    @torch.inference_mode()
    def _setup(self, up, vectorized):
        # Use all 256 experts. A smaller test table checks indices on the host.
        m, k = (1024, 2048) if up else (2048, 512)
        mod = importlib.import_module(self.kernel.__name__ + ".exponent")
        raw = torch.randn(256, m, k, device=self.device).mul_(0.015625).bfloat16()
        raw[0, 0].zero_()
        raw[255, 1, ::4] *= 2**18
        self.ids = torch.tensor(
            [[255, 0, 1, 2, 3, 4 + i, 16 + i, 32 + i] for i in range(7)],
            dtype=torch.long,
            device=self.device,
        )
        self.x = torch.randn(7 if up else 56, k, dtype=raw.dtype, device=self.device)
        self.ref_x = self.x.repeat_interleave(8, 0) if up else self.x
        self.ref_w = raw[self.ids.flatten()]
        settings = {"paired": True, "vectorized": vectorized}
        binding = mod.qualify(raw.device, **settings)
        self.w = mod.Exponents(raw, binding, **settings)
        if not self.w.paired or self.w.vectorized is not vectorized:
            raise RuntimeError("Incorrect expert layout")
        self.benchmark_up7()
        _check_projection(self.out, self.verify_up7())

    def setup_up7(self):
        self._setup(True, False)

    def setup_down7(self):
        self._setup(False, False)

    def setup_vector_up7(self):
        self._setup(True, True)

    def setup_vector_down7(self):
        self._setup(False, True)

    @torch.inference_mode()
    def benchmark_up7(self):
        self.out = self.w.project(self.x, self.ids)

    @torch.inference_mode()
    def verify_up7(self):
        return torch.bmm(self.ref_w, self.ref_x[:, :, None]).squeeze(-1)

    benchmark_down7 = benchmark_vector_up7 = benchmark_vector_down7 = benchmark_up7
    verify_down7 = verify_vector_up7 = verify_vector_down7 = verify_up7


class LiveRows(Benchmark):
    """Every field per 8- or 32-position expert assignment must match."""

    bitwise_verification = True
    seed = 617

    @torch.inference_mode()
    def _setup(self, active, *, width=64, tile=8):
        self.tile = tile
        rows = [
            [255, 0, 1, 2, 3, i % 64 + 4, i % 64 + 68, i % 64 + 132]
            for i in range(width)
        ]
        # Encode bit 63 in a signed device word without an out-of-range cast.
        bits = sum(1 << i for i in active)
        self.live = (
            None
            if width > 64
            else torch.tensor(
                [bits - (1 << 64) if bits >= (1 << 63) else bits],
                device=self.device,
                dtype=torch.int64,
            )
        )
        self.ids = torch.tensor(rows, device=self.device, dtype=torch.long)
        self.binding = self.kernel.front.qualify(self.ids.device)
        jobs = [[-1] * (tile + 1) for _ in range(width * 8)]
        by_expert = {}
        for i in active:
            for j, key in enumerate(rows[i]):
                by_expert.setdefault(key, []).append(i * 8 + j)
        for key, places in by_expert.items():
            for start in range(0, len(places), tile):
                chunk = places[start : start + tile]
                jobs[chunk[0]][: 1 + len(chunk)] = [key, *chunk]
        self.reference = torch.tensor(jobs, device=self.device, dtype=torch.int32)
        self.benchmark_mixed64()
        if self.out.dtype != self.reference.dtype or not torch.equal(
            self.out, self.reference
        ):
            raise RuntimeError("Wrong live row mapping")

    def setup_tile_mask64(self):
        self._setup([i for i in range(64) if i % 3 == 0 or i >= 32], tile=32)

    def setup_tile_all128(self):
        self._setup(range(128), width=128, tile=32)

    def setup_mixed64(self):
        self._setup([i for i in range(64) if i % 3 == 1 or i == 63])

    def setup_last64(self):
        self._setup([63])

    @torch.inference_mode()
    def benchmark_mixed64(self):
        self.out = self.kernel.front._gather(
            self.binding, self.ids, self.live, tile=self.tile
        )

    def verify_mixed64(self):
        return self.reference

    benchmark_tile_mask64 = benchmark_tile_all128 = benchmark_mixed64
    verify_tile_mask64 = verify_tile_all128 = verify_mixed64
    benchmark_last64 = benchmark_mixed64
    verify_last64 = verify_mixed64


class SharedProjection(Benchmark):
    bitwise_verification = True
    seed = 187

    @torch.inference_mode()
    def _setup(self, width, tail):
        mod = importlib.import_module(self.kernel.__name__ + ".gate_kv")
        self.x = torch.randn(width, 2048, device=self.device, dtype=torch.bfloat16)
        raw = (
            torch.randn(1024 + tail, 2048, device=self.device).mul_(0.015625).bfloat16()
        )
        raw[0, :128] = 0
        raw[1, ::32] *= 2**-14
        self.ref = raw.split((512, 512, tail))
        self.table = None
        if tail == 256:
            bits = torch.arange(65536, device=self.device).short().view(torch.bfloat16)
            self.table = F.silu(bits)
        self.weights = mod.Rows(raw, mod.qualify(raw.device))
        self.benchmark_gate3()
        _check_projection(self.out, self.verify_gate3())

    def setup_gate3(self):
        self._setup(3, 256)

    def setup_kv8(self):
        self._setup(8, 128)

    def setup_index8(self):
        self._setup(8, 640)

    @torch.inference_mode()
    def benchmark_gate3(self):
        # The CLI expects a single tensor. Include both outputs in its check.
        self.out = torch.cat(self.weights.project(self.x, self.table), dim=-1)

    @torch.inference_mode()
    def verify_gate3(self):
        a, b, c = (_linear(self.x, w) for w in self.ref)
        if self.table is not None:
            return torch.cat((F.silu(a) * b, c), dim=-1)
        return torch.cat((a, b, c), dim=-1)

    benchmark_kv8 = benchmark_index8 = benchmark_gate3
    verify_kv8 = verify_index8 = verify_gate3


class FirstMaximum(Benchmark):
    """Compare output token IDs, never the deliberately masked full tensor."""

    bitwise_verification = True
    seed = 113981
    cuda_graph = True

    @torch.no_grad()
    def _setup(self, width):
        raw = torch.randn(248320, 2048, device=self.device).mul_(0.02).bfloat16()
        raw[128:130, 0] = 16
        raw[10:12, 1] = 16
        raw[248044, 1] = raw[248046, 1] = 32
        self.x = torch.randn(width, 2048, device=self.device, dtype=raw.dtype)
        self.binding = self.kernel.front.qualify(self.x.device) if width > 8 else None
        if width > 8 and self.binding is None:
            raise RuntimeError("Missing wide Rust projection")
        self.x[:2].zero_()
        self.x[0, 0] = self.x[1, 1] = 1
        weight = self.kernel.lossless.encode(raw.view(97, 2560, 2048))
        self.kernel.lanes.transform(weight)
        self.index = self.kernel.winner.Index(weight, gain=raw[:4].flatten().clone())
        self.ref = raw
        self.benchmark_screen4()
        gold = _linear(self.x, self.ref)
        alive = self.scores.isfinite()
        if int(self.kept) != int(alive.sum()):
            raise RuntimeError("Incorrect count of finite BF16 scores")
        _check_projection(self.scores[alive], gold[alive])
        ids = self._choose(gold)
        if ids[:, :2].tolist() != [[128, 248044], [128, 10]] or not torch.equal(
            self.out, ids
        ):
            raise RuntimeError("Ties or end-of-sequence choices changed")

    def setup_screen4(self):
        self._setup(3)

    def setup_panel16(self):
        self._setup(16)

    def setup_panel32(self):
        self._setup(32)

    @staticmethod
    def _choose(scores):
        x = scores.float()
        ids = x.argmax(-1)
        x[:, 248044] = -torch.inf
        x[:, 248046] = -torch.inf
        return torch.stack((ids, x.argmax(-1)))

    @torch.inference_mode()
    def benchmark_screen4(self):
        self.scores, self.kept = self.index.masked(self.x, wide=self.binding)
        self.out = self._choose(self.scores)

    @torch.inference_mode()
    def verify_screen4(self):
        return self._choose(_linear(self.x, self.ref))

    benchmark_panel16 = benchmark_panel32 = benchmark_screen4
    verify_panel16 = verify_panel32 = verify_screen4


class ResidualMixer(Benchmark):
    """Both BF16 mixer projections, including the rounded SiLU lookup."""

    bitwise_verification = True
    cuda_graph = True
    seed = 42952

    @torch.inference_mode()
    def _setup(self, rows):
        from types import SimpleNamespace

        self.ops = importlib.import_module(self.kernel.__name__ + ".mixer")
        fragments = importlib.import_module(self.kernel.__name__ + ".loss_frag")
        self.x = torch.randn(rows, 1, 8192, device=self.device, dtype=torch.bfloat16)
        self.binding = self.ops.front.qualify(self.x.device)
        patterns = torch.arange(65536, device=self.device, dtype=torch.int32)
        self.table = F.silu(patterns.short().view(torch.bfloat16))

        def weight(shape):
            data = torch.randn(shape, device=self.device).mul_(0.015625).bfloat16()
            # Include both packed exponents and the fallback literal table.
            data[:, 0] = 0.125
            data[:, 1, 31::128] *= 2**18
            packed = self.ops.lossless.encode(data)
            fragments.transform(packed)
            if (
                not self.ops._layout(packed, shape, self.x.device)
                or not self.ops._tags(packed).item()
            ):
                raise RuntimeError("Bad mixer storage")
            return SimpleNamespace(packed=packed), data[0]

        down, self.down = weight(self.ops._DOWN)
        up, self.up = weight(self.ops._UP)
        self.pair = SimpleNamespace(input_mix_weight_down=down, input_mix_weight_up=up)
        self.benchmark_rows17()
        _check_projection(self.out, self.verify_rows17())

    def setup_rows17(self):
        self._setup(17)

    def setup_rows32(self):
        self._setup(32)

    def setup_rows33(self):
        self._setup(33)

    def setup_rows64(self):
        self._setup(64)

    def setup_rows65(self):
        self._setup(65)

    def setup_rows128(self):
        self._setup(128)

    @torch.inference_mode()
    def benchmark_rows17(self):
        self.out = self.ops.project(self.binding, self.x, self.pair, self.table)

    @torch.inference_mode()
    def verify_rows17(self):
        # Original single-token GEMV and BF16 scaling. Never read self.out.
        hidden = F.silu(_linear(self.x, self.down) * 0.25)
        return _linear(hidden, self.up)

    benchmark_rows32 = benchmark_rows33 = benchmark_rows17
    benchmark_rows64 = benchmark_rows65 = benchmark_rows128 = benchmark_rows17
    verify_rows32 = verify_rows33 = verify_rows17
    verify_rows64 = verify_rows65 = verify_rows128 = verify_rows17


class TiledExperts(Benchmark):
    """A full 32-position expert job and a one-position tail share a projection."""

    bitwise_verification = True
    seed = 8163

    @torch.inference_mode()
    def _setup(self, up):
        m, k = (1024, 2048) if up else (2048, 512)
        mod = importlib.import_module(self.kernel.__name__ + ".exponent")
        raw = torch.randn(256, m, k, device=self.device).mul_(0.015625).bfloat16()
        raw[0, 0].zero_()
        raw[255, 1, ::4] *= 2**18
        labels = [[255, 0, 1, 2, 3, 4 + i, 48 + i, 96 + i] for i in range(33)]
        self.ids = torch.tensor(labels, dtype=torch.long, device=self.device)
        self.x = torch.randn(33 if up else 264, k, dtype=raw.dtype, device=self.device)
        self.binding = mod.qualify(raw.device)
        self.w = mod.Exponents(raw, self.binding)
        self.reference = torch.cat(
            [
                torch.bmm(
                    raw[row],
                    (
                        self.x[i : i + 1].expand(8, -1)
                        if up
                        else self.x[i * 8 : i * 8 + 8]
                    ).unsqueeze(2),
                ).squeeze(2)
                for i, row in enumerate(self.ids)
            ]
        )
        self.benchmark_up33()
        _check_projection(self.out, self.reference)

    def setup_up33(self):
        self._setup(True)

    def setup_down33(self):
        self._setup(False)

    @torch.inference_mode()
    def benchmark_up33(self):
        plan = self.kernel.front._gather(self.binding, self.ids, tile=32)
        self.out = self.w.project(self.x, self.ids, mapped=plan)

    def verify_up33(self):
        return self.reference

    benchmark_down33 = benchmark_up33
    verify_down33 = verify_up33


class CyclicPaths(Benchmark):
    """Unique, exact closed paths mixed with full ties in neighboring half warps."""

    bitwise_verification = True
    seed = 1903

    @torch.inference_mode()
    def _setup(self, bits):
        paths = 4096
        mask = (1 << bits) - 1
        rows = torch.arange(paths)
        first = (rows * 13 + 7) & 15
        symbols = (rows[:, None] * 3 + torch.arange(32) * 7) & mask
        symbols[:, -2] = first >> bits
        symbols[:, -1] = first & mask
        table = torch.arange(1, 1 + (16 << bits), dtype=torch.float32)
        scale = torch.where(torch.arange(paths // 4) % 2 == 1, -1.0, 1.0)
        state = first
        values = []
        for digit in symbols.T:
            edge = (state << bits) | digit
            values.append(table[edge])
            state = edge & 15
        if not torch.equal(state, first):
            raise RuntimeError("An expected zero-cost path is open")
        x = torch.stack(values, 1) * scale.repeat_interleave(4)[:, None]
        prior = torch.ones_like(x)
        # With all costs equal, lowest predecessor and seed win.
        prior[1::11] = 0
        symbols[1::11] = 0
        self.reference = symbols.byte().to(self.device)
        self.args = (
            x.bfloat16().to(self.device),
            torch.ones_like(x, device=self.device),
            prior.to(self.device),
            scale.to(self.device),
            table.to(self.device),
            bits,
        )
        self.ring = importlib.import_module(self.kernel.__name__ + ".ring")
        self.benchmark_w2()
        if self.out.dtype != torch.uint8 or not torch.equal(self.out, self.reference):
            raise RuntimeError("Changed cyclic symbols or tie order")

    def setup_w2(self):
        self._setup(2)

    def setup_w3(self):
        self._setup(3)

    @torch.inference_mode()
    def benchmark_w2(self):
        self.out = self.ring.encode(*self.args)

    def verify_w2(self):
        return self.reference

    benchmark_w3 = benchmark_w2
    verify_w3 = verify_w2


class _TrellisCases:
    """Eight routes per row, using identical synthetic bits for both projections."""

    h16 = False

    @torch.inference_mode()
    def _setup(self, up, positions, rust, *, table=False):
        m, k = (1024, 2048) if up else (2048, 512)
        n = 64
        self.up = up
        self.rust = rust
        self.ops = importlib.import_module(
            self.kernel.__name__ + (".hproj" if self.h16 else ".w3")
        )
        base = self.kernel.trellis.Expert((n, m, k), 3, 128, self.device, cyclic=True)
        for t in (base.low, base.high):
            t.random_(-(1 << 15), 1 << 15)
        base.column.uniform_(0.5, 1.5)
        base.scale.uniform_(-0.03, 0.03)
        base.scale.view(-1)[::127] = -0.0
        if self.h16:
            self.w = self.ops.parity.Coded.empty(base, "h16")
            self.w.code.random_(-(1 << 31), 1 << 31)
        else:
            self.w = base
        # One repeated expert, two groups of four and 48 singletons
        # for an eight-position job. Every row has eight distinct IDs.
        rows = [[63, 61 + j // 4, *range(6 * j, 6 * j + 6)] for j in range(positions)]
        self.labels = torch.tensor(rows, device=self.device)
        self.x = torch.randn(
            positions if up else 8 * positions,
            k,
            dtype=torch.bfloat16,
            device=self.device,
        )
        self.portable = self.w.reference()
        self._reference()
        if self.h16:
            if rust:
                self.ops.transform(self.w, table=table)
        elif rust:
            self.ops.transform(self.w)
        else:
            self.ops.fragments.transform(self.w)
        self.benchmark_up1()
        _check_projection(self.out, self.verify_up1())

    @torch.inference_mode()
    def _reference(self):
        self.ref_w = self.portable.index_select(0, self.labels.flatten())
        self.ref_x = self.x.repeat_interleave(8, dim=0) if self.up else self.x.clone()

    def setup_up1(self):
        self._setup(True, 1, True)

    def setup_down1(self):
        self._setup(False, 1, True)

    def setup_up8(self):
        self._setup(True, 8, True)

    def setup_down8(self):
        self._setup(False, 8, True)

    def setup_triton_up1(self):
        self._setup(True, 1, False)

    def setup_triton_down1(self):
        self._setup(False, 1, False)

    def setup_triton_up8(self):
        self._setup(True, 8, False)

    def setup_triton_down8(self):
        self._setup(False, 8, False)

    @torch.inference_mode()
    def benchmark_up1(self):
        # The regular decoder owns its graph context. Here HF performs
        # capture, after _setup ran an eager check on these same tensors.
        context = self.ops.checks._CAPTURING
        token = context.set(True)
        try:
            self._project()
        finally:
            context.reset(token)

    def _project(self):
        multi = self.labels.size(0) > 1
        if self.rust or not self.h16:
            mapped = self.ops.fragments.coalesce(self.labels) if multi else None
            ops = self.ops if self.rust else self.ops.fragments
            self.out = ops.project(self.x, self.w, self.labels, mapped=mapped)
        else:
            route = self.labels.flatten().sort() if multi else None
            self.out = self.kernel.kernels.project(self.x, self.w, self.labels, route)

    @torch.inference_mode()
    def verify_up1(self):
        return torch.cat(
            [
                torch.bmm(w, x.unsqueeze(-1)).squeeze(-1)
                for w, x in zip(self.ref_w.split(8), self.ref_x.split(8), strict=True)
            ]
        )

    benchmark_down1 = benchmark_up8 = benchmark_down8 = benchmark_up1
    benchmark_triton_up1 = benchmark_triton_up8 = benchmark_up1
    benchmark_triton_down1 = benchmark_triton_down8 = benchmark_up1
    verify_down1 = verify_up8 = verify_down8 = verify_up1
    verify_triton_up1 = verify_triton_up8 = verify_up1
    verify_triton_down1 = verify_triton_down8 = verify_up1


class H16Experts(_TrellisCases, Benchmark):
    """Match W3 H16 projections before and after the fragment permutation.

    The input is a synthetic *code stream*. There is no model or calibration
    dataset. Reference weights are reconstructed once in portable order.
    """

    bitwise_verification = True
    cuda_graph = True
    seed = 884215

    h16 = True

    def setup_table_up1(self):
        self._setup(True, 1, True, table=True)

    def setup_table_down1(self):
        self._setup(False, 1, True, table=True)

    def setup_table_up8(self):
        self._setup(True, 8, True, table=True)

    def setup_table_down8(self):
        self._setup(False, 8, True, table=True)

    benchmark_table_up1 = benchmark_table_up8 = _TrellisCases.benchmark_up1
    benchmark_table_down1 = benchmark_table_down8 = _TrellisCases.benchmark_up1
    verify_table_up1 = verify_table_up8 = _TrellisCases.verify_up1
    verify_table_down1 = verify_table_down8 = _TrellisCases.verify_up1


class CyclicExperts(_TrellisCases, Benchmark):
    """Bare cyclic W3 with one, four and eight positions and the same router."""

    bitwise_verification = True
    cuda_graph = True
    seed = 884216

    def setup_up4(self):
        self._setup(True, 4, True)

    def setup_down4(self):
        self._setup(False, 4, True)

    def setup_triton_up4(self):
        self._setup(True, 4, False)

    def setup_triton_down4(self):
        self._setup(False, 4, False)

    benchmark_up4 = benchmark_down4 = _TrellisCases.benchmark_up1
    benchmark_triton_up4 = benchmark_triton_down4 = _TrellisCases.benchmark_up1
    verify_up4 = verify_down4 = _TrellisCases.verify_up1
    verify_triton_up4 = verify_triton_down4 = _TrellisCases.verify_up1


class EmbeddingRows(Benchmark):
    """Serve rows in place. Each PLE lookup uses 16 grams per text token."""

    bitwise_verification = True
    cuda_graph = True
    seed = 5019

    @torch.inference_mode()
    def _setup(self, n, *, grams, edges=False):
        self.params = {
            "tokens": n,
            "rows": n * 16 if grams else n,
            "table": "ngram" if grams else "token",
            "edges": edges,
        }
        api = importlib.import_module(self.kernel.__name__ + ".embeddings")
        if grams:
            table = self.kernel.trellis.Table(65536, 3, self.device)
            table.weight.random_(-32768, 32768)
            table.high.random_(0, 256)
            table.scale.view(torch.int16).random_(12726, 13734)
            table.scale[1::2].neg_()
            # Exactly 32 literals and a separate full-literal fallback.
            table.scale[:32].fill_(-0.0)
            table.scale[512:545].fill_(0.5)
            self.ids = torch.randint(65536, (n, 16), device=self.device)
            if edges:
                self.ids[0, :6] = torch.tensor(
                    [0, 31, 32, 512, 544, 65535], device=self.device
                )
            self.original = table
            self.compact = api._Grams(table)
        else:
            raw = torch.randn(8192, 2048, device=self.device).mul_(0.008).bfloat16()
            raw[0, ::4].fill_(-0.0)
            raw[0, 1::4].fill_(2.0**-126)
            raw[0, 2::4].fill_(0.03125)
            raw[0, 3::4].fill_(0.00390625)
            self.ids = torch.randint(8192, (n,), device=self.device)
            if edges:
                self.ids[0] = 0
            self.original = torch.nn.Embedding.from_pretrained(raw)
            self.compact = api._Tokens(raw)
        self.benchmark_token1()
        _check_projection(self.out, self.verify_token1())

    def setup_token_edge(self):
        self._setup(1, grams=False, edges=True)

    def setup_gram_edge(self):
        self._setup(1, grams=True, edges=True)

    def setup_token1(self):
        self._setup(1, grams=False)

    def setup_token8(self):
        self._setup(8, grams=False)

    def setup_token128(self):
        self._setup(128, grams=False)

    def setup_token2048(self):
        self._setup(2048, grams=False)

    def setup_gram1(self):
        self._setup(1, grams=True)

    def setup_gram8(self):
        self._setup(8, grams=True)

    def setup_gram128(self):
        self._setup(128, grams=True)

    def setup_gram2048(self):
        self._setup(2048, grams=True)

    @torch.inference_mode()
    def benchmark_token1(self):
        self.out = self.compact(self.ids)

    @torch.inference_mode()
    def verify_token1(self):
        return self.original(self.ids)

    benchmark_token_edge = benchmark_gram_edge = benchmark_token1
    verify_token_edge = verify_gram_edge = verify_token1
    benchmark_token8 = benchmark_token128 = benchmark_token2048 = benchmark_token1
    benchmark_gram1 = benchmark_gram8 = benchmark_gram128 = benchmark_gram2048 = (
        benchmark_token1
    )
    verify_token8 = verify_token128 = verify_token2048 = verify_token1
    verify_gram1 = verify_gram8 = verify_gram128 = verify_gram2048 = verify_token1


class InjectAndNormalize(Benchmark):
    """Two BF16 outputs. Check both in setup, return the normalized tensor for timing."""

    bitwise_verification = True
    cuda_graph = True
    seed = 5392

    @torch.inference_mode()
    def _setup(self, n):
        self.params = {"tokens": n, "groups": 4, "width": 2048}

        def sample(*shape):
            return torch.randn(shape, dtype=torch.bfloat16, device=self.device)

        self.x, self.y, self.f = sample(1, n, 8192), sample(1, n, 2048), sample(1, n, 4)
        self.weight = sample(8192)
        self.x[:, 0].fill_(-0.0)
        self.y[:, 0].fill_(-0.0)
        self.x[:, 1].mul_(2.0**-127)
        self.y[:, 1].mul_(2.0**-130)
        self.weight[::23].fill_(-1)
        self.binding = self.kernel.front.qualify(self.x.device)
        if self.binding is None:
            raise RuntimeError("Expected the qualified GB10 prefill package")
        self.ops = self.kernel.front.residual_norm
        self.benchmark_prompt()
        ref = self.verify_prompt()
        _check_projection(self.joined, self.reference_joined)
        _check_projection(self.out, ref)

    def setup_prompt(self):
        self._setup(256)

    def setup_partial(self):
        self._setup(1025)

    def setup_long(self):
        self._setup(8192)

    @torch.inference_mode()
    def benchmark_prompt(self):
        self.joined, self.out = self.ops._run(
            self.binding, self.x, self.y, self.f, self.weight
        )

    @torch.inference_mode()
    def verify_prompt(self):
        self.reference_joined = self.x + (
            self.y.unsqueeze(-2) * self.f.unsqueeze(-1)
        ).flatten(-2)
        x = self.reference_joined.float().unflatten(-1, (4, 2048))
        y = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)
        return (y.flatten(-2) * (1.0 + self.weight.float())).bfloat16()

    benchmark_partial = benchmark_long = benchmark_prompt
    verify_partial = verify_long = verify_prompt


class W3Routes(Benchmark):
    """Time the tuned and original CUDA kernels on identical, precomputed jobs.

    No model required. Check both against independently decoded BF16 weights
    and batched PyTorch products before either CUDA graph is captured.
    """

    bitwise_verification = True
    cuda_graph = True
    seed = 1447

    @torch.inference_mode()
    def _setup(self, up, width, sharing):
        self.params = {
            "part": "up" if up else "down",
            "requests": width,
            "sharing": sharing,
            "experts": 256,
        }
        self.ops = importlib.import_module(self.kernel.__name__ + ".w3")
        m, k = (1024, 2048) if up else (2048, 512)
        self.w = self.kernel.trellis.Expert(
            (256, m, k), 3, 128, self.device, cyclic=True
        )
        for codes in (self.w.low, self.w.high):
            codes.random_(-32768, 32768)
        self.w.column.uniform_(0.25, 1.75)
        self.w.scale.uniform_(-0.25, 0.25)
        self.w.scale.view(torch.int16).flatten()[:8] = torch.tensor(
            [0, -32768, 1, -32767, 1023, -31745, 1024, -31744],
            device=self.device,
            dtype=torch.int16,
        )
        self.x = torch.randn(
            (width if up else width * 8, k), device=self.device, dtype=torch.bfloat16
        )
        self.x[:, 3::47] = -0.0
        self.labels = torch.tensor(
            [[(row // sharing) * 8 + i for i in range(8)] for row in range(width)],
            device=self.device,
            dtype=torch.long,
        )
        self.binding = self.kernel.front.qualify(self.x.device)
        if self.binding is None:
            raise RuntimeError("Missing GB10 binding")
        self.jobs = self._schedule()
        portable = self.w.reference(0, 8 * ((width + sharing - 1) // sharing))
        inputs = self.x.repeat_interleave(8, 0) if up else self.x
        expected = torch.cat(
            [
                torch.bmm(portable.index_select(0, ids), xs.unsqueeze(-1)).squeeze(-1)
                for ids, xs in zip(self.labels, inputs.split(8), strict=True)
            ]
        )
        self.ops.transform(self.w)
        with self.kernel.front.observe() as calls:
            self.benchmark_eight_unique()
        key = (
            "w3_up4"
            if width == 8
            else ("w3_planar_tiles_up" if up else "w3_planar_tiles_down")
        )
        if calls != [key]:
            raise RuntimeError("Wrong W3 launch")
        _check_projection(self.out, expected)
        _check_projection(self.verify_eight_unique(), expected)

    def _schedule(self):
        return self.kernel.front._gather(
            self.binding, self.labels, tile=self.labels.size(0)
        )

    @torch.inference_mode()
    def _project(self, selected):
        context = self.ops.checks._CAPTURING
        token = context.set(True)
        try:
            with self.kernel.front.w3_routes(selected):
                return self.ops.project(self.x, self.w, self.labels, self.jobs)
        finally:
            context.reset(token)

    def benchmark_eight_unique(self):
        self.out = self._project(True)

    def verify_eight_unique(self):
        return self._project(False)

    def setup_eight_unique(self):
        self._setup(True, 8, 1)

    def setup_eight_shared(self):
        self._setup(True, 8, 8)

    def setup_up_1(self):
        self._setup(True, 32, 1)

    def setup_up_3(self):
        self._setup(True, 32, 3)

    def setup_up_4(self):
        self._setup(True, 32, 4)

    def setup_up_5(self):
        self._setup(True, 32, 5)

    def setup_up_32(self):
        self._setup(True, 32, 32)

    def setup_down_1(self):
        self._setup(False, 32, 1)

    def setup_down_3(self):
        self._setup(False, 32, 3)

    def setup_down_4(self):
        self._setup(False, 32, 4)

    def setup_down_5(self):
        self._setup(False, 32, 5)

    def setup_down_32(self):
        self._setup(False, 32, 32)

    benchmark_eight_shared = benchmark_eight_unique
    benchmark_up_1 = benchmark_eight_unique
    benchmark_up_3 = benchmark_eight_unique
    benchmark_up_4 = benchmark_eight_unique
    benchmark_up_5 = benchmark_eight_unique
    benchmark_up_32 = benchmark_eight_unique
    benchmark_down_1 = benchmark_eight_unique
    benchmark_down_3 = benchmark_eight_unique
    benchmark_down_4 = benchmark_eight_unique
    benchmark_down_5 = benchmark_eight_unique
    benchmark_down_32 = benchmark_eight_unique

    verify_eight_shared = verify_eight_unique
    verify_up_1 = verify_eight_unique
    verify_up_3 = verify_eight_unique
    verify_up_4 = verify_eight_unique
    verify_up_5 = verify_eight_unique
    verify_up_32 = verify_eight_unique
    verify_down_1 = verify_eight_unique
    verify_down_3 = verify_eight_unique
    verify_down_4 = verify_eight_unique
    verify_down_5 = verify_eight_unique
    verify_down_32 = verify_eight_unique


class MixedExperts(Benchmark):
    """Compare one mixed Rust launch per job class with lossless re-encoding.

    Both paths read the same 256 experts after quantization. PyTorch is
    only needed as a third, independent check during setup. Precompute
    schedules outside timing, including grouped jobs of all four sizes.
    """

    bitwise_verification = True
    cuda_graph = True
    seed = 1449

    @torch.inference_mode()
    def _setup(self, part, width, sharing):
        self.ops = self.kernel.kernels.mixed
        self.plan = None
        self.jobs = None
        up = part == "up"
        m, k = (1024, 2048) if up else (2048, 512)
        dev = torch.empty(0, device=self.device).device
        self.binding = self.kernel.front.qualify(dev)
        if self.binding is None:
            raise RuntimeError("Missing GB10 binding")
        w = self.kernel.trellis.Expert((256, m, k), 3, 128, dev, cyclic=True)
        for codes in (w.low, w.high):
            codes.random_(-32768, 32768)
        w.column.uniform_(0.25, 1.75)
        w.scale.uniform_(-0.25, 0.25)
        w.scale.view(torch.int16)[:, 0, :4] = torch.tensor(
            [0, -32768, 1, -32767], device=dev, dtype=torch.int16
        )
        p = self.kernel.microscale.Expert((256, m, k), dev)
        p.low.random_(-(1 << 31), 1 << 31)
        bits = [3, 4] * 128
        choose = (torch.arange(256, device=dev) % 2 == 0).view(256, 1, 1)
        raw = torch.where(choose, w.reference(), p.reference())
        self.ops.w3.transform(w)
        self.bank = self.ops.select(w, p.low, bits)
        exponent = importlib.import_module(self.kernel.__name__ + ".exponent")
        self.lossless = exponent.Exponents(raw, self.binding)
        _check_projection(self.lossless.restore(), raw)
        if width:
            self.labels = torch.tensor(
                [[(row // sharing) * 8 + i for i in range(8)] for row in range(width)],
                device=dev,
                dtype=torch.long,
            )
            self.jobs = self._schedule()
            hits = ["mixed_" + ("tiles_" if width > 16 else "") + part]
            rows = width if up else width * 8
        else:
            counts = torch.tensor([1, 1, 8, 8, 17, 17, 81, 81], device=dev)
            self.labels = torch.arange(8, device=dev).repeat_interleave(counts)
            _, self.plan = self.kernel.kernels.schedule(self.labels)
            hits = [
                "mixed_" + size + "_" + part for size in ("one", "short", "mid", "long")
            ]
            rows = self.labels.numel()
        self.params = {
            "part": part,
            "requests": width,
            "sharing": sharing,
            "experts": 256,
            "w3": 128,
            "slots": self.labels.numel(),
        }
        self.x = torch.randn((rows, k), device=dev, dtype=torch.bfloat16)
        self.x[:, 3::47] = -0.0
        if width:
            inputs = self.x.repeat_interleave(8, 0) if up else self.x
            expected = torch.cat(
                [
                    torch.bmm(raw.index_select(0, ids), xs.unsqueeze(-1)).squeeze(-1)
                    for ids, xs in zip(self.labels, inputs.split(8), strict=True)
                ]
            )
        else:
            expected = F.grouped_mm(self.x, raw.transpose(1, 2), offs=self.plan[0])
        with self.kernel.front.observe() as calls:
            self.out = self._project(self.bank)
        if calls != hits:
            raise RuntimeError("Unexpected mixed projection launch")
        _check_projection(self.out, expected)
        _check_projection(self._project(self.lossless), expected)

    def _schedule(self):
        width = self.labels.size(0)
        if width == 1:
            return None
        return self.kernel.front._gather(
            self.binding, self.labels, tile=8 if width <= 16 else 32
        )

    @torch.inference_mode()
    def _project(self, bank):
        context = self.ops.checks._CAPTURING
        token = context.set(True)
        try:
            if self.plan is not None:
                return bank.grouped(self.x, self.plan)
            return bank.project(self.x, self.labels, mapped=self.jobs)
        finally:
            context.reset(token)

    def benchmark_up_direct(self):
        self.out = self._project(self.bank)

    def verify_up_direct(self):
        return self._project(self.lossless)

    def setup_up_direct(self):
        self._setup("up", 1, 1)

    def setup_up_eight(self):
        self._setup("up", 8, 1)

    def setup_up_unique(self):
        self._setup("up", 32, 1)

    def setup_up_shared(self):
        self._setup("up", 32, 4)

    def setup_up_wide(self):
        self._setup("up", 128, 8)

    def setup_up_grouped(self):
        self._setup("up", 0, 0)

    def setup_down_direct(self):
        self._setup("down", 1, 1)

    def setup_down_eight(self):
        self._setup("down", 8, 1)

    def setup_down_unique(self):
        self._setup("down", 32, 1)

    def setup_down_shared(self):
        self._setup("down", 32, 4)

    def setup_down_wide(self):
        self._setup("down", 128, 8)

    def setup_down_grouped(self):
        self._setup("down", 0, 0)

    benchmark_up_eight = benchmark_up_direct
    benchmark_up_unique = benchmark_up_direct
    benchmark_up_shared = benchmark_up_direct
    benchmark_up_wide = benchmark_up_direct
    benchmark_up_grouped = benchmark_up_direct
    benchmark_down_direct = benchmark_up_direct
    benchmark_down_eight = benchmark_up_direct
    benchmark_down_unique = benchmark_up_direct
    benchmark_down_shared = benchmark_up_direct
    benchmark_down_wide = benchmark_up_direct
    benchmark_down_grouped = benchmark_up_direct

    verify_up_eight = verify_up_direct
    verify_up_unique = verify_up_direct
    verify_up_shared = verify_up_direct
    verify_up_wide = verify_up_direct
    verify_up_grouped = verify_up_direct
    verify_down_direct = verify_up_direct
    verify_down_eight = verify_up_direct
    verify_down_unique = verify_up_direct
    verify_down_shared = verify_up_direct
    verify_down_wide = verify_up_direct
    verify_down_grouped = verify_up_direct


class UnrolledMixed(Benchmark):
    """Compare two launch shapes on identical mixed expert banks and jobs."""

    bitwise_verification = True
    cuda_graph = True
    seed = 1449
    _schedule = MixedExperts._schedule
    _project = MixedExperts._project

    @torch.inference_mode()
    def _setup(self, part, width, sharing):
        # Includes the independent BF16 projection, not timed by this study.
        with self.kernel.mixed_decode(False):
            MixedExperts._setup(self, part, width, sharing)
        gold = self.out
        with self.kernel.front.observe() as calls:
            self.benchmark_up_one()
        if calls != ["mixed_unrolled_" + part]:
            raise RuntimeError("Expected one unrolled mixed projection")
        _check_projection(self.out, gold)
        _check_projection(self.verify_up_one(), gold)

    def benchmark_up_one(self):
        with self.kernel.mixed_decode():
            self.out = self._project(self.bank)

    def verify_up_one(self):
        with self.kernel.mixed_decode(False):
            return self._project(self.bank)

    def setup_up_one(self):
        self._setup("up", 1, 1)

    def setup_up_three(self):
        self._setup("up", 3, 1)

    def setup_up_four(self):
        self._setup("up", 4, 2)

    def setup_up_seven(self):
        self._setup("up", 7, 1)

    def setup_up_eight(self):
        self._setup("up", 8, 1)

    def setup_up_shared(self):
        self._setup("up", 8, 8)

    def setup_down_one(self):
        self._setup("down", 1, 1)

    def setup_down_three(self):
        self._setup("down", 3, 1)

    def setup_down_four(self):
        self._setup("down", 4, 2)

    def setup_down_seven(self):
        self._setup("down", 7, 1)

    def setup_down_eight(self):
        self._setup("down", 8, 1)

    def setup_down_shared(self):
        self._setup("down", 8, 8)

    benchmark_up_three = benchmark_up_one
    benchmark_up_four = benchmark_up_one
    benchmark_up_seven = benchmark_up_one
    benchmark_up_eight = benchmark_up_one
    benchmark_up_shared = benchmark_up_one
    benchmark_down_one = benchmark_up_one
    benchmark_down_three = benchmark_up_one
    benchmark_down_four = benchmark_up_one
    benchmark_down_seven = benchmark_up_one
    benchmark_down_eight = benchmark_up_one
    benchmark_down_shared = benchmark_up_one

    verify_up_three = verify_up_one
    verify_up_four = verify_up_one
    verify_up_seven = verify_up_one
    verify_up_eight = verify_up_one
    verify_up_shared = verify_up_one
    verify_down_one = verify_up_one
    verify_down_three = verify_up_one
    verify_down_four = verify_up_one
    verify_down_seven = verify_up_one
    verify_down_eight = verify_up_one
    verify_down_shared = verify_up_one


class ExpertScale(Benchmark):
    """One 2,048 by 512 expert projection. Serialize every returned bit on both paths."""

    bitwise_verification = True
    cuda_graph = True
    seed = 2098

    @torch.inference_mode()
    def _setup(self, bits, cyclic, rank):
        self.bits, self.cyclic, self.rank = bits, cyclic, rank
        self.t = self.kernel.trellis
        self.x = (torch.randn((1, 2048, 512), device=self.device) * 0.022).bfloat16()
        dev = self.x.device
        if not self.kernel.checks.supported(dev):
            raise ValueError("Use the pinned GB10 in inference mode")
        self.col = torch.rand((1, 1, 512), device=dev).clamp_min(2**-14)
        self.prior = torch.randn_like(self.col)
        count = self.x.numel() // 128
        self.lo = torch.randint(
            -32768, 32768, (count * 4, 4), dtype=torch.int16, device=dev
        )
        self.hi = torch.randint(
            0, 256, self.lo.shape if bits == 3 else (0,), dtype=torch.uint8, device=dev
        )
        self.scale = torch.rand(count, device=dev).half()
        self.x.view(-1, 128)[0].fill_(-0.0)
        self.prior[0, 0, :128] = 0.0
        self.scale[:3] = self.scale.new_tensor([-0.0, 2**-24, 1.0])
        if rank:
            self.scale[3::2].neg_()
        self.book = self.t._book(bits, dev)
        self.params = {
            "bits": bits,
            "cyclic": cyclic,
            "operation": "rank" if rank else "fit",
            "panels": count,
        }
        self.benchmark_fit_w2_open()
        expected = self.verify_fit_w2_open()
        if self.out.numel() != count * (4 if rank else 10) or not torch.equal(
            self.out, expected
        ):
            raise RuntimeError("Scale, error or energy mismatch")

    @staticmethod
    def _bytes(values):
        # No numerical cast or tolerance. The CLI sees the scale, squared
        # error and energy together, or just the FP32 cost when ranking.
        blocks = [v.view(torch.uint8) for v in values]
        return blocks[0] if len(blocks) == 1 else torch.cat(blocks)

    @torch.inference_mode()
    def benchmark_fit_w2_open(self):
        context = self.kernel.checks._CAPTURING
        token = context.set(torch.cuda.is_current_stream_capturing())
        try:
            with self.kernel.rust_panel_fit() as calls:
                result = self.t.panel_fit._run(
                    self.x,
                    self.col,
                    self.prior,
                    128,
                    self.book,
                    self.bits,
                    (self.lo, self.hi, self.scale),
                    self.cyclic,
                    rank=self.rank,
                )
                if calls != {"panel_" + self.params["operation"] + str(self.bits): 1}:
                    raise RuntimeError("Expected one CUDA Rust scale launch")
                self.out = self._bytes((result,) if self.rank else result)
        finally:
            context.reset(token)

    @torch.inference_mode()
    def verify_fit_w2_open(self):
        q = self.t._unpack(self.lo, self.hi, self.bits)
        y = self.t._rows(self.t._decode(q, self.book, self.bits, cyclic=self.cyclic))
        x = self.x.float()

        def stored(s):
            return ((y * s.float()[:, None]).view_as(x) * self.col).bfloat16().float()

        if self.rank:
            delta = (x - stored(self.scale)) * self.prior
            return self._bytes((delta.view(-1, 128).square().sum(-1),))
        target = (x * self.prior).view(-1, 128)
        m = ((y.view_as(x) * self.col) * self.prior).view(-1, 128)
        a, b = (target * m).sum(-1), m.square().sum(-1)
        fit = torch.where(b > 0, a / b, self.scale.float()).clamp(0, 65504).half()

        def cost(s):
            z = (stored(s) * self.prior).view_as(target)
            return (target - z).square().sum(-1), z.square().sum(-1)

        old, power = cost(self.scale)
        error, alt = cost(fit)
        change = error < old
        return self._bytes(
            (
                torch.where(change, fit, self.scale),
                torch.minimum(error, old),
                torch.where(change, alt, power),
            )
        )

    def setup_fit_w2_open(self):
        self._setup(2, False, False)

    def setup_fit_w2_cyclic(self):
        self._setup(2, True, False)

    def setup_fit_w3_open(self):
        self._setup(3, False, False)

    def setup_fit_w3_cyclic(self):
        self._setup(3, True, False)

    def setup_rank_w2_open(self):
        self._setup(2, False, True)

    def setup_rank_w2_cyclic(self):
        self._setup(2, True, True)

    def setup_rank_w3_open(self):
        self._setup(3, False, True)

    def setup_rank_w3_cyclic(self):
        self._setup(3, True, True)

    benchmark_fit_w2_cyclic = benchmark_fit_w2_open
    benchmark_fit_w3_open = benchmark_fit_w2_open
    benchmark_fit_w3_cyclic = benchmark_fit_w2_open
    benchmark_rank_w2_open = benchmark_fit_w2_open
    benchmark_rank_w2_cyclic = benchmark_fit_w2_open
    benchmark_rank_w3_open = benchmark_fit_w2_open
    benchmark_rank_w3_cyclic = benchmark_fit_w2_open

    verify_fit_w2_cyclic = verify_fit_w2_open
    verify_fit_w3_open = verify_fit_w2_open
    verify_fit_w3_cyclic = verify_fit_w2_open
    verify_rank_w2_open = verify_fit_w2_open
    verify_rank_w2_cyclic = verify_fit_w2_open
    verify_rank_w3_open = verify_fit_w2_open
    verify_rank_w3_cyclic = verify_fit_w2_open


class AffineMaximum(Benchmark):
    """Full W4g32 target against two ways of eliminating vocabulary rows."""

    bitwise_verification = True
    cuda_graph = True
    seed = 14159

    @torch.inference_mode(False)
    @torch.no_grad()
    def _setup(self, positions, native):
        packing = importlib.import_module(self.kernel.__name__ + ".packing")
        target = packing.Packed((97, 2560, 2048), 4, 32, self.device)
        target.low.random_(-(1 << 31), 1 << 31)
        target.scale.fill_(1.0 / 128)
        target.bias.fill_(-8.0 / 128)
        target.column.fill_(1)
        # Products of small integers / 128. Every exact partial sum
        # before conversion to BF16 fits in FP32, independent of order.
        s = target.scale.view(-1, 64)
        b = target.bias.view(-1, 64)
        anchors = [128, 129, 10, 11, 248044, 248046]
        s[anchors] = 0
        b[anchors] = 0
        b[128:130, 0] = 1
        b[129, 1] = 0.25
        b[10:12, 2] = 16
        b[248044, 2] = b[248046, 2] = 32
        x = torch.randint(-127, 128, (positions, 2048), device=self.device).bfloat16()
        x[:2].zero_()
        x[0, 0] = 128
        x[0, 32] = 1
        x[1, 64] = 1
        x[2:, :96] = 0
        self.x = x
        # Unpacked reference is created independently of the lane permutation.
        raw = target.reference().view(248320, 2048)
        self.reference = raw
        self.kernel.lanes.transform(target)
        self.w = target
        self.params = {
            "positions": positions,
            "native": native,
            "vocab": 248320,
            "group": 32,
        }
        if native:
            module = importlib.import_module(self.kernel.__name__ + ".native_head")
            self.index = module.NativeIndex(target)
        else:
            gain = torch.zeros(8192, device=x.device, dtype=x.dtype)
            self.index = self.kernel.winner.Index(target, gain=gain)
        self.benchmark_native2()
        gold = _linear(x, raw)
        _check_projection(self.kernel.lanes.gemv(x, target), gold)
        live = self.scores.isfinite()
        if int(self.kept) != int(live.sum()):
            raise RuntimeError("Unexpected number of exact W4 scores")
        _check_projection(self.scores[live], gold[live])
        ids = FirstMaximum._choose(gold)
        if ids[:, :2].tolist() != [[128, 248044], [128, 10]] or not torch.equal(
            self.out, ids
        ):
            raise RuntimeError("Wrong first BF16 maximum or EOS policy")
        if native:
            # 128 and 128.25 both round to BF16 128. A premature FP32
            # decision would pick 129, even with exact activation coding.
            estimate, _ = self.index.filter(x)
            if int(estimate[0].argmax()) != 129:
                raise RuntimeError("The planted rounding disagreement disappeared")

    def setup_native2(self):
        self._setup(2, True)

    def setup_native4(self):
        self._setup(4, True)

    def setup_native8(self):
        self._setup(8, True)

    def setup_grouped2(self):
        self._setup(2, False)

    def setup_grouped4(self):
        self._setup(4, False)

    def setup_grouped8(self):
        self._setup(8, False)

    @torch.inference_mode()
    def benchmark_native2(self):
        context = self.kernel.checks._CAPTURING
        token = context.set(torch.cuda.is_current_stream_capturing())
        try:
            self.scores, self.kept = self.index.masked(self.x)
            self.out = FirstMaximum._choose(self.scores)
        finally:
            context.reset(token)

    @torch.inference_mode()
    def verify_native2(self):
        return FirstMaximum._choose(self.kernel.lanes.gemv(self.x, self.w))

    benchmark_native4 = benchmark_native8 = benchmark_native2
    benchmark_grouped2 = benchmark_grouped4 = benchmark_grouped8 = benchmark_native2
    verify_native4 = verify_native8 = verify_native2
    verify_grouped2 = verify_grouped4 = verify_grouped8 = verify_native2


class NestedExperts(Benchmark):
    """Same 32 routed experts, independently decoded at three prefix widths."""

    bitwise_verification = True
    cuda_graph = True
    seed = 8128

    @torch.inference_mode()
    def _setup(self, bits, up):
        mod = importlib.import_module(self.kernel.__name__ + ".progressive")
        m, k = (1024, 2048) if up else (2048, 512)
        d = self.device
        raw = torch.randint(0, 256, (32, m, k // 32, 16), device=d, dtype=torch.uint8)
        self.params = {"positions": 4, "experts": 32, "up": up, "bits": bits}
        self.labels = torch.randperm(32, device=d).view(4, 8)
        # Integer multiples of 1/1024, with every partial sum exactly
        # representable in FP32 even at 2048 * 128 * 15.
        self.x = torch.randint(-15, 16, (4 if up else 32, k), device=d).bfloat16()
        count = 16 << (bits - 1)
        levels = (
            (torch.arange(1, count + 1, device=d).float() / 1024)
            .bfloat16()
            .view(16, -1)
        )
        self.ref = mod.reference(raw[..., : 4 * bits].contiguous(), levels, bits)
        self.w = mod.load_prefix(raw, levels, bits)
        self.benchmark_up2()
        _check_projection(self.out, self.verify_up2())

    def setup_up2(self):
        self._setup(2, True)

    def setup_down2(self):
        self._setup(2, False)

    def setup_up3(self):
        self._setup(3, True)

    def setup_down3(self):
        self._setup(3, False)

    def setup_up4(self):
        self._setup(4, True)

    def setup_down4(self):
        self._setup(4, False)

    @torch.inference_mode()
    def benchmark_up2(self):
        context = self.kernel.checks._CAPTURING
        token = context.set(torch.cuda.is_current_stream_capturing())
        try:
            self.out = self.w.project(self.x, self.labels)
        finally:
            context.reset(token)

    @torch.inference_mode()
    def verify_up2(self):
        labels = self.labels.flatten()
        valid = (labels >= 0) & (labels < 32)
        x = self.x.repeat_interleave(8, 0) if self.params["up"] else self.x
        ref = torch.bmm(self.ref[labels.clamp(0, 31)], x.unsqueeze(-1)).squeeze(-1)
        return ref.masked_fill_(~valid[:, None], 0)

    benchmark_up3 = benchmark_up4 = benchmark_up2
    benchmark_down2 = benchmark_down3 = benchmark_down4 = benchmark_up2
    verify_up3 = verify_up4 = verify_up2
    verify_down2 = verify_down3 = verify_down4 = verify_up2


class AdaptiveLaneExperts(Benchmark):
    """Project the same Qwen4-shaped inputs using both layouts of each table."""

    bitwise_verification = True
    cuda_graph = True
    seed = 9307

    # BF16 bit patterns from the training split, one row of each reflected pair.
    # Keep the Hub package usable without any checkpoint or results directory.
    grid: ClassVar[dict] = {
        2: [
            [48317, 48054, 15421, 15616],
            [48267, 15066, 15525, 15664],
            [48389, 48067, 15490, 15654],
            [48325, 14924, 15568, 15720],
            [48416, 48172, 15456, 15706],
            [48461, 48163, 15531, 15756],
            [48351, 15134, 15617, 15775],
            [48439, 48047, 15597, 15858],
        ],
        3: [
            [48342, 48266, 48147, 47823, 15293, 15459, 15552, 15630],
            [48374, 48290, 48184, 47917, 15321, 15499, 15599, 15663],
            [48402, 48297, 48151, 14990, 15415, 15536, 15621, 15687],
            [48417, 48342, 48244, 48012, 15320, 15517, 15636, 15709],
            [48432, 48336, 48214, 47817, 15404, 15557, 15653, 15744],
            [48467, 48377, 48257, 47950, 15398, 15568, 15682, 15766],
            [48514, 48396, 48272, 47940, 15430, 15604, 15720, 15801],
            [48629, 48433, 48292, 47749, 15500, 15643, 15779, 15957],
        ],
    }

    # Even rows of the mirrored pair tables in pair-fit/result.json.
    # Store the BF16 bytes inline so the Hub package has no model dependency.
    centers: ClassVar[dict] = {
        2: (
            "a5bce8bce63ac4bcae3cb5bc423daabc00bd0dbc17bc09bc273c6cbbf43c07bb"
            "b4bc163c76bb063c2d3c903cf13c923c03bdfd3c14bce33cd13b363dfd3c273d"
            "75bb01bd3a3c81bc053d9fbc3c3d2b3ab1bc85bc0ebb5abbb23c9f3b373ddb3c"
            "a6bc403b5cbcab3c923b643c983cf63c23bd6e3ce9bc3e3d3bbb213dba3c783d"
            "b63a20bdbf3ce1bc0b3d4cbb703d343c85bcb0bc893b36bc5a3cd23b043dd53c"
            "2fbd92bc6ebc14bba8bb6b3c0a3cf73c66bd093ce5bc503c89bc193d843b743d"
            "bc3c18bd993c0abc033d483c373d323d01bbd3bc92bafab9cd3ba43c723c3e3d"
            "0fbd01bda8bc22bc99bc663c64bc263da2bdf5bb3abd4b3b3ebd1c3df1bc983d"
            "1fbd61bd76bc0fbd1a3c02bd223d08bd30bd67bc22bc94bb553c03bc883d14bc"
            "0bbd473c12bcb23c573c6a3c193d673b22bd453d18bc763d863c2e3d653d0c3d"
            "64bc64bdd33c62bdf13cbbbc9d3db8bcd2bcc2bc023a83bcbe3c223b893df53c"
            "51bdaabba1bc563b0e3b543cca3c053d6fbd163d8ebc043d43bc903dec3c963d"
            "db3b49bd583c81bc2d3d68bc723d633c58bcc4bc86bb9c3ab63c273c7c3d793d"
            "09bd87bbb8bca93c293bd73cc53c343d6bbdc63c57bd823d74bc533d733baa3d"
            "153b41bd273de7bc143d783cc33d033d71bc55bc503c1dbc083b7b3c033dd83d"
            "40bd06bdffbc5e3c60bb3e3d27ba703e47be45bbdfbd0f3ca2bd513d9bbce93d"
        ),
        3: (
            "cebcfdbc47bc0abd0cbbf9bc983bc3bc1f3c09bd943cc4bc0c3d0bbdf33cc1bc"
            "cabcacbc67bcbbbcbabbacbc843a80bc2e3c8ebc953c5abce73c6dbc2f3d7bbc"
            "10bd90bc95bc61bc16bc4dbcc2ba04bcec3b1bbc673ca7bbc53cbabb0e3db3bb"
            "e8bc0dbc98bca1bb21bc90bbcbba0c39d83bedb9a23cdd3af43c4c3b323d5b3b"
            "d9bcc43a90bc7a3b15bc443b17bb063cba3b063c5b3cd73bbc3c293c0e3d4b3c"
            "04bd393cb7bc3d3c45bc2b3ca9bb843c6a3b843c4c3c7d3ca63ca33cf03cc23c"
            "f1bcee3cc0bcb03c73bc953c0ebccb3cf239c83c2a3cd23c9f3cff3c293d023d"
            "21bd293dbcbc1c3d75bcfa3c3bbc2a3d5c3a0d3d993a473d8b3c373dfb3c203d"
            "2fbc3cbd8bbb12bdf53b26bda23c02bda23ca1bc0b3da0bc323dd5bb7b3d08bc"
            "79bcfebc6cbbc7bcf23bebbc003c9dbc6e3c39bcd53c25bc093defba573dc03b"
            "f5bcf8bc88bca4bce5bb7dbc143b4ebc0c3ca3bb933cb4bace3ccf3b1f3d003c"
            "debc73bc8abc26bc11bcdcbb34ba8cbbb53b503b653c073c033d933c4c3d9c3c"
            "27bd96bcc2bc22bb66bc8e399ebb613bc03a3a3c183c903cac3c893c0e3dfe3c"
            "11bdb7bbeebcc83b98bc113c13bc483c2abba93cce3be53c8b3cd63cc53c113d"
            "26bd053c18bdb83cd5bc8a3c6ebca83c5ebc0d3d67bb053d663c1d3df23c4c3d"
            "4bbd9d3c57bd123d00bd1b3dbbbceb3cabbc403de9bb403d993b2a3d3a3c803d"
            "01bb26bd9f3c29bd923cd8bc033ddfbc153d51bc293daaba773dc43b813dc73c"
            "f1bb67bdb43be9bc2b3c81bcb53c81bca73cacbbef3c043b263d453c443df03c"
            "98bc16bd05bcd4bc15ba8cbcce3be1bb413c343a9a3cf43bd83c7f3c0b3dd03c"
            "b1bcbfbc40bc68bc76bbbbbb183a533b073c293c763c963cb13ce73c1f3d343d"
            "18bdd2bcc2bc3dbc6bbc69bb36bccb3b3fbb4a3c803ba43c1c3cf43cc73c2d3d"
            "2fbd50bc03bd9dbbb9bc883b92bc7a3c0bbca93c63bb203d23bbeb3c193c293d"
            "42bd36b910bdf73b2bbd993ceabca73c85bcec3c86bc2e3dd1bb573d863c623d"
            "8abdfab861bd4d3c7bbde53c32bd053de3bc103d11bd4a3da8bc733dc23a833d"
            "e93c3dbda53c0ebd163debbc093d5bbc453d17bc403d093c403dc83c803d223d"
            "483c65bd433cc7bcbe3ca9bcaa3c12bcf63cb0ba003d273cf83cbb3c413d2f3d"
            "5a3839bdb53b0abd063c6abc3d3c8abb913c753b9c3c693c8a3cce3c013d1f3d"
            "10bc0cbd77babcbc7fbb4fbc043b84bbc13bc63be23b8e3c903c193dd23c683d"
            "98bc51bd6abcbebc67bc31bce5bbb8baa6bb113c8ebb9f3c723bf93c1c3c513d"
            "d8bc0bbdd7bc97bcc8bcbdbb81bc7f3b86bc803c35bcf13c61bc4f3d26bb2c3d"
            "22bdc0bc4fbd41bc1ebdd3baddbcda3b0fbd813cc9bcd83cddbc2e3d2ebc873d"
            "63bde6bc89bd58bc59bd923b8ebd4e3c55bdc63c22bdf63c47bd463d02bd813d"
            "17bd54bdbcbc2bbd04bc18bdc33958bd553c1abdc83c5fbd3f3d29bd8c3d0ebd"
            "3ebd11bdd4bcd9bc27bcb9bc0d3be3bc5b3caebcd43cf5bc263dbebc803d95bc"
            "36bd87bcebbc53bc75bc48bcbab970bc553c23bcda3c6cbc493d56bc553dd13a"
            "19bd2dbbb5bc94ba1bbc15bb053b4bbb513c7b3acb3c87ba1d3d5bbb973dcf3b"
            "46bdbc3bf1bc103c81bc2a3c9bbb043cbe3b1b3c9e3c313c063d353c6b3d8a3c"
            "3dbdba3ce8bcb03c5ebcbe3c9cbaaa3c343ca13cca3cce3c303db23c9c3d033d"
            "22bd213da8bc133d53bc413d79bb0f3d343c023dbc3c3f3d1f3d1c3d683d533d"
            "4abd7f3deebc5b3db9bc923dbdbb7c3deb3b473d4a3c933d103d783d283d9a3d"
            "9fbc80bd913a98bd823b57bd553c17bdfc3c2bbd363df4bc7b3d2dbdb83d92bc"
            "3fbd53bd86bc3abd57bb0dbd003cb3bcb03cc4bc063d91bc643d91bc9a3db5bb"
            "19bd0cbda8bce6bcdfbba5bc4c3b23bc943c16bc083d72bb6e3df3b9bc3da63c"
            "14bd84bcb2bc58bc32bcfcbb50bbb03a2a3cdf3ac53cd13b363d163c903db23c"
            "61bd96bc0abda8baa0bc063b28bc4d3c133b513c743c853c033db23c513d0e3d"
            "6fbd653b22bd613cc0bc7b3c3dbcd33c1e3bd83c923cf43c053d313d963d4d3d"
            "98bda23c43bdf53ce4bc013db0bc4b3ddebb263d2e3c313db43c843d433d823d"
            "9fbd363d82bd6a3d2abd583d07bd9e3d1bbc993d4eba6e3da93bad3dd03cac3d"
            "1f3cb7bd903c80bd283d88bd0d3d2abd123dbfbc723dbbbca93ddabbe13d813c"
            "a6bc9cbda6bb62bd2f3c2dbd943cd4bccd3c2fbc2d3df8bb653d0d3ca23d933c"
            "d7bc54bd4fbc10bd3f3acdbc243c52bc933cca3a0a3d013c783d033dc03d283d"
            "04bd07bd79bca1bca6bb24bc423b4b39133c3c3cb73c9d3c203de73c813d863d"
            "65bd23bd02bd81bca3bcb3bb2ebc9d3b6cbb893c033cd53ca93c203d323d563d"
            "78bd51bc31bd8cbbe6bcf03b99bc953c4ebc063d0f3b283df13c8b3d273dbd3d"
            "aebdabbb3bbd533c5fbdf63c04bdef3c18bd673d6fbc563db13b8f3d843ccf3d"
            "d8bdd63bc6bd263d9cbddf3c69bd473d4ebda53df1bcbd3d89bca43d7cbce03d"
            "d53c14be923dbabda83d80bd163e25bde73dd3bcbf3d3e3b093e453a4a3e873d"
            "5dbbfdbdad3c85bdbe3c18bd383dc5bc3e3d98ba3f3daa3c953d213dd43dae3d"
            "53bca6bd06ba3cbdfc3bb7bcc93c58bcca3cfe3bee3c0f3d6c3da13d943c843e"
            "1bbdf2bd17bce0bc09bc15bc183c96bbfd3a003c513cba3c023d8d3d843d233e"
            "87bdc9bdf2bc33bdc7bc9cbc89bcbd3bd4bb9f3cc5ba163d2e3c5f3d853c163e"
            "a7bd86bd3fbdacbc07bd55bb0dbd7e3cb5bc003da8bc643d233aca3da63bcf3e"
            "07be2bbd9dbd80bc77bdcc3bb1bdf13c51bd193d89bd923d34bddb3d4cba473e"
            "d0be173c2bbe91bb86beafbb57bed13ceabd973d51be153ea3bd0c3e5abd683e"
        ),
    }

    @classmethod
    def _pairs(cls, bits, device):
        data = bytearray.fromhex(cls.centers[bits])
        first = torch.frombuffer(data, dtype=torch.bfloat16).reshape(8, -1, 2)
        return torch.stack((first, -first), 1).reshape(16, -1, 2).to(device)

    @torch.inference_mode()
    def _setup(self, bits, up, padded, *, stream=False, pairs=False):
        import hashlib

        module = ".pair_tables" if pairs else ".lane_tables"
        mod = importlib.import_module(self.kernel.__name__ + module)
        d = self.device
        m, k = (1024, 2048) if up else (2048, 512)
        rng = torch.Generator(device=d).manual_seed(self.seed)
        if pairs:
            levels = self._pairs(bits, d)
        else:
            first = (
                torch.tensor(self.grid[bits], device=d, dtype=torch.int32)
                .short()
                .view(torch.bfloat16)
            )
            levels = torch.stack((first, -first), 1).reshape(16, -1)
        enc = mod.Encoder(levels)
        self.labels = torch.randperm(32, device=d, generator=rng).view(4, 8)
        self.x = torch.randn(
            4 if up else 32, k, device=d, generator=rng, dtype=torch.bfloat16
        )
        w = (torch.randn((32, m, k), device=d, generator=rng) * 0.02).bfloat16()
        raw = enc.encode(w)
        # Decode from canonical words before the layout-specific shuffle.
        self.ref = mod.reference(raw, levels)
        self.w = enc.pack(raw, padded=padded)
        self.stream = stream
        h = hashlib.sha256()
        source = hashlib.sha256()
        for value in (self.x, self.labels, w):
            source.update(value.contiguous().view(torch.uint8).cpu().numpy())
        for value in (self.x, self.labels, levels, raw):
            h.update(value.contiguous().view(torch.uint8).cpu().numpy())
        self.params = {
            "positions": 4,
            "experts": 32,
            "up": up,
            "bits": bits,
            "padded": padded,
            "bytes": self.w.low.nbytes + self.w.table.nbytes,
            "input_sha256": h.hexdigest(),
        }
        self.params["source_sha256"] = source.hexdigest()
        if pairs:
            self.params["pairs"] = True
        if stream:
            self.params["stream"] = True
        with self.kernel.front.observe() as calls:
            self.benchmark_up2()
        mode = 40 if padded else 10 * bits + 5
        family = "pair" if pairs else "lane"
        key = (
            f"{family}{mode}"
            + ("_stream" if stream else "")
            + ("_up" if up else "_down")
        )
        if calls != [key]:
            raise RuntimeError(f"Expected only {key}, got {calls}")
        _check_projection(self.out, self.verify_up2())

    def setup_up2(self):
        self._setup(2, True, False)

    def setup_up2_wide(self):
        self._setup(2, True, True)

    def setup_up3(self):
        self._setup(3, True, False)

    def setup_up3_wide(self):
        self._setup(3, True, True)

    def setup_down2(self):
        self._setup(2, False, False)

    def setup_down2_wide(self):
        self._setup(2, False, True)

    def setup_down3(self):
        self._setup(3, False, False)

    def setup_down3_wide(self):
        self._setup(3, False, True)

    @torch.inference_mode()
    def verify_up2(self):
        # Eight routes per independent request, as in single-token generation.
        x = self.x.repeat_interleave(8, 0) if self.params["up"] else self.x
        result = []
        for ids, rows in zip(self.labels, x.split(8), strict=True):
            y = torch.bmm(self.ref[ids.clamp(0, 31)], rows.unsqueeze(-1)).squeeze(-1)
            result.append(y.masked_fill_(~((ids >= 0) & (ids < 32))[:, None], 0))
        return torch.cat(result)

    @torch.inference_mode()
    def benchmark_up2(self):
        context = self.kernel.checks._CAPTURING
        token = context.set(torch.cuda.is_current_stream_capturing())
        try:
            self.out = self.w.project(self.x, self.labels, stream=self.stream)
        finally:
            context.reset(token)

    def setup_up2_stream(self):
        self._setup(2, True, False, stream=True)

    def setup_up2_pair(self):
        self._setup(2, True, False, pairs=True)

    benchmark_up2_pair = benchmark_up2
    verify_up2_pair = verify_up2

    def setup_up2_pair_wide(self):
        self._setup(2, True, True, pairs=True)

    benchmark_up2_pair_wide = benchmark_up2
    verify_up2_pair_wide = verify_up2

    def setup_up3_pair(self):
        self._setup(3, True, False, pairs=True)

    benchmark_up3_pair = benchmark_up2
    verify_up3_pair = verify_up2

    def setup_up3_pair_wide(self):
        self._setup(3, True, True, pairs=True)

    benchmark_up3_pair_wide = benchmark_up2
    verify_up3_pair_wide = verify_up2

    def setup_down2_pair(self):
        self._setup(2, False, False, pairs=True)

    benchmark_down2_pair = benchmark_up2
    verify_down2_pair = verify_up2

    def setup_down2_pair_wide(self):
        self._setup(2, False, True, pairs=True)

    benchmark_down2_pair_wide = benchmark_up2
    verify_down2_pair_wide = verify_up2

    def setup_down3_pair(self):
        self._setup(3, False, False, pairs=True)

    benchmark_down3_pair = benchmark_up2
    verify_down3_pair = verify_up2

    def setup_down3_pair_wide(self):
        self._setup(3, False, True, pairs=True)

    benchmark_down3_pair_wide = benchmark_up2
    verify_down3_pair_wide = verify_up2

    benchmark_up2_stream = benchmark_up2
    verify_up2_stream = verify_up2

    def setup_up3_stream(self):
        self._setup(3, True, False, stream=True)

    benchmark_up3_stream = benchmark_up2
    verify_up3_stream = verify_up2

    def setup_down2_stream(self):
        self._setup(2, False, False, stream=True)

    benchmark_down2_stream = benchmark_up2
    verify_down2_stream = verify_up2

    def setup_down3_stream(self):
        self._setup(3, False, False, stream=True)

    benchmark_down3_stream = benchmark_up2
    verify_down3_stream = verify_up2

    benchmark_up2_wide = benchmark_up2
    verify_up2_wide = verify_up2
    benchmark_up3 = benchmark_up2
    verify_up3 = verify_up2
    benchmark_up3_wide = benchmark_up2
    verify_up3_wide = verify_up2
    benchmark_down2 = benchmark_up2
    verify_down2 = verify_up2
    benchmark_down2_wide = benchmark_up2
    verify_down2_wide = verify_up2
    benchmark_down3 = benchmark_up2
    verify_down3 = verify_up2
    benchmark_down3_wide = benchmark_up2
    verify_down3_wide = verify_up2


class SignedAttention(Benchmark):
    """Compare layout and FMA operand type with identical signed INT8 inputs."""

    cuda_graph = True
    bitwise_verification = True
    seed = 4317

    @torch.inference_mode()
    def _setup(self, rows, kind, paired, *, mixed=False, interleaved=False, quad=False):
        import hashlib

        self.ops = importlib.import_module(self.kernel.__name__ + ".int8_panel")
        signed = self.ops.signed
        shapes = {
            "joint": (signed.Q, signed.Z),
            "query": (signed.Q,),
            "output": (signed.OUT,),
        }[kind]
        k = shapes[0][-1]
        rng = torch.Generator(device=self.device).manual_seed(self.seed)
        self.x = torch.randn(
            rows, 1, k, device=self.device, dtype=torch.bfloat16, generator=rng
        )
        self.x[0].fill_(-0.0)
        self.x[1, :, 7::16] *= 2.0**-45
        self.x[-1] = -self.x[-2]
        self.binding = self.kernel.front.qualify(self.x.device)
        self.paired = paired
        self.mixed = mixed
        self.interleaved = interleaved
        self.quad = quad
        self.matrices = []
        self.weights = []
        h = hashlib.sha256()

        def add(t):
            h.update(t.contiguous().view(torch.uint8).cpu().numpy())

        add(self.x)
        for shape in shapes:
            w = signed.symmetric.Symmetric(shape, self.x.device)
            w.low.random_(-128, 128, generator=rng)
            w.scale.uniform_(0.0001, 0.03125, generator=rng)
            w.scale.view(torch.int16).flatten()[:5] = torch.tensor(
                [1, 1023, 1024, 1025, 0x7BFF], device=self.device, dtype=torch.int16
            )
            add(w.low)
            add(w.scale)
            # Decode dense weights before the row/column shuffle for CUDA.
            reference = w.reference().view(-1, k)
            self.weights.append(reference)
            signed.symmetric.transform(w, fragments=False)
            self.matrices.append(self.kernel.PackedLinear(w).eval())
        self.params = {
            "rows": rows,
            "columns": k,
            "outputs": sum(w.size(0) for w in self.weights),
            "paired": paired,
            "mixed": mixed,
            "input_sha256": h.hexdigest(),
        }
        if rows == 128:
            self.params["interleaved"] = interleaved
        if quad:
            self.params["quad"] = True
        key = (
            ("z_" if kind == "joint" else "")
            + "panel_i8_"
            + (
                "query_"
                if quad and kind == "query"
                else "quad_"
                if quad
                else "mixed_"
                if mixed
                else "paired_"
                if paired
                else ""
            )
            + str(k)
            + ("_128" if interleaved else "_32")
        )
        with self.kernel.front.observe() as calls:
            self._run()
        if calls != [key] * (4 if rows == 128 and not interleaved else 1):
            raise RuntimeError(f"Expected only {key}, got {calls}")
        _check_projection(self.out, self._reference())

    @torch.inference_mode()
    def _run(self):
        with self.kernel.front.paired_panel(self.paired, mixed=self.mixed):
            if len(self.x) == 128 and not self.interleaved:
                # Both benchmarks return one contiguous result per matrix.
                # Assemble the four 32-row views inside the timed region.
                panels = [
                    self.ops.project(self.binding, x, *self.matrices)
                    for x in self.x.split(32)
                ]
                outputs = tuple(torch.cat(rows) for rows in zip(*panels, strict=True))
            else:
                outputs = self.ops.project(
                    self.binding,
                    self.x,
                    *self.matrices,
                    interleaved=self.interleaved,
                    quad=self.quad,
                )
        self.out = torch.cat(outputs, dim=-1) if len(outputs) == 2 else outputs[0]

    @torch.inference_mode()
    def _reference(self):
        outputs = [_linear(self.x, w) for w in self.weights]
        return torch.cat(outputs, dim=-1) if len(outputs) == 2 else outputs[0]

    def setup_joint29(self):
        self._setup(29, "joint", False)

    def setup_joint29_paired(self):
        self._setup(29, "joint", True)

    def setup_joint29_mixed(self):
        self._setup(29, "joint", True, mixed=True)

    def setup_joint32(self):
        self._setup(32, "joint", False)

    def setup_joint32_paired(self):
        self._setup(32, "joint", True)

    def setup_joint32_mixed(self):
        self._setup(32, "joint", True, mixed=True)

    def setup_query29(self):
        self._setup(29, "query", False)

    def setup_query29_paired(self):
        self._setup(29, "query", True)

    def setup_query29_mixed(self):
        self._setup(29, "query", True, mixed=True)

    def setup_query32(self):
        self._setup(32, "query", False)

    def setup_query32_paired(self):
        self._setup(32, "query", True)

    def setup_query32_mixed(self):
        self._setup(32, "query", True, mixed=True)

    def setup_output29(self):
        self._setup(29, "output", False)

    def setup_output29_paired(self):
        self._setup(29, "output", True)

    def setup_output29_mixed(self):
        self._setup(29, "output", True, mixed=True)

    def setup_output32(self):
        self._setup(32, "output", False)

    def setup_output32_paired(self):
        self._setup(32, "output", True)

    def setup_output32_mixed(self):
        self._setup(32, "output", True, mixed=True)

    benchmark_joint29 = _run
    verify_joint29 = _reference
    benchmark_joint29_paired = _run
    verify_joint29_paired = _reference
    benchmark_joint29_mixed = _run
    verify_joint29_mixed = _reference
    benchmark_joint32 = _run
    verify_joint32 = _reference
    benchmark_joint32_paired = _run
    verify_joint32_paired = _reference
    benchmark_joint32_mixed = _run
    verify_joint32_mixed = _reference
    benchmark_query29 = _run
    verify_query29 = _reference
    benchmark_query29_paired = _run
    verify_query29_paired = _reference
    benchmark_query29_mixed = _run
    verify_query29_mixed = _reference
    benchmark_query32 = _run
    verify_query32 = _reference
    benchmark_query32_paired = _run
    verify_query32_paired = _reference
    benchmark_query32_mixed = _run
    verify_query32_mixed = _reference
    benchmark_output29 = _run
    verify_output29 = _reference
    benchmark_output29_paired = _run
    verify_output29_paired = _reference
    benchmark_output29_mixed = _run
    verify_output29_mixed = _reference
    benchmark_output32 = _run
    verify_output32 = _reference
    benchmark_output32_paired = _run
    verify_output32_paired = _reference
    benchmark_output32_mixed = _run
    verify_output32_mixed = _reference

    def setup_joint128_panels(self):
        self._setup(128, "joint", True, mixed=True, interleaved=False)

    benchmark_joint128_panels = _run
    verify_joint128_panels = _reference

    def setup_joint128_interleaved(self):
        self._setup(128, "joint", True, mixed=True, interleaved=True)

    benchmark_joint128_interleaved = _run
    verify_joint128_interleaved = _reference

    def setup_query128_panels(self):
        self._setup(128, "query", True, mixed=True, interleaved=False)

    benchmark_query128_panels = _run
    verify_query128_panels = _reference

    def setup_query128_interleaved(self):
        self._setup(128, "query", True, mixed=True, interleaved=True)

    benchmark_query128_interleaved = _run
    verify_query128_interleaved = _reference

    def setup_output128_panels(self):
        self._setup(128, "output", True, mixed=True, interleaved=False)

    benchmark_output128_panels = _run
    verify_output128_panels = _reference

    def setup_output128_interleaved(self):
        self._setup(128, "output", True, mixed=True, interleaved=True)

    benchmark_output128_interleaved = _run
    verify_output128_interleaved = _reference

    def setup_joint128_quad(self):
        self._setup(128, "joint", True, mixed=True, interleaved=True, quad=True)

    benchmark_joint128_quad = _run
    verify_joint128_quad = _reference

    def setup_query128_quad(self):
        self._setup(128, "query", True, mixed=True, interleaved=True, quad=True)

    benchmark_query128_quad = _run
    verify_query128_quad = _reference

    def setup_output128_quad(self):
        self._setup(128, "output", True, mixed=True, interleaved=True, quad=True)

    benchmark_output128_quad = _run
    verify_output128_quad = _reference


class W3TileLoads(Benchmark):
    """Replay real top-eight IDs with deterministic synthetic weights.

    The bytes are the 32 x 8 unsigned route IDs from layer 17 of the public
    GPUwerk replay at three zero-based decode steps. No weights or
    prompts are downloaded. Route sorting and activation layout changes
    take place before timing. Verification uses the ordinary W3 path and
    setup checks both against eight independent decoded weights per token.
    """

    seed = 4657
    cuda_graph = True
    bitwise_verification = True
    _choices: ClassVar[dict[int, str]] = {
        0: (
            "23c84d568c27e7c6c8234d56c624e74123c84d568cfbc62723c84d56c68ce727"
            "23c88c4d4c56cd2723c84d568cc627fb23c84d568c454c2723c8564d8cc6271d"
            "23c8564d8cf4279123c856f08c4dc691238c56ddfb91c84d238c56ddfb274dda"
            "23c84d568c27c6e7c8234d56c624e74123c84d568cc6fb2723c84d56c68ce71d"
            "23c84d568c27e7c6c8234d56c624e74123c84d568cfbc62723c84d56c68ce71d"
            "23c84d8c4c56cde723c84d568c27c6fb23c84d568c454ccd23c8564d8cc627cd"
            "23c8564d8c27f4c623c8564d8ce7cd1d238c56ddfb274d91238c56ddfb274d65"
            "23c84d568c27e7c6c8234d56c624410523c84d568cc6fb2723c84d56c68ce71d"
        ),
        248: (
            "5825bfa43b0e02a6bf7095a42952d6e7a5589f5da4707fb058bf7033367fa442"
            "e6f128b2e1ef4c16a1fd40420e545810b8a5675a1103c28170a18140d058a893"
            "8fbf0ddcfc83d5e7ab33529ce7a6bf75bdcf9cfb1d23c82716fbcfd438b464e4"
            "c3d64842f7b4fbbf7742e4b4d65d172f8bb402fb17d4cf38c3a602bffb520e3b"
            "02b4abfb8da4e4bf58a6b45d02320e0338fe5da4a10dd4582fd50dddbf139b7f"
            "e6efb246f128571658b40ed07040818b11b8a558f233819e9881d01790c2ac1c"
            "45c7177028e6c2f3abd2d5527a337d455f632dfee84aed2e535f4aed2f54e874"
            "5e7f29e1bf783a77c86b23d2ab33c64d38dd0d545d8f29a033bfd5a59f7f7a70"
        ),
        510: (
            "3360e7f448698327a36826ef5a62e133cfced46ba45dfb362f0d5e6369d5784a"
            "e645d38446c7f3106a13abb4bfa92f02d3224c115af145185a5881b0982eba40"
            "82dc1853273c45f1585ebf8f810478955f354bdcbc98da766bcff4d469a4c8ed"
            "d6e7e1a47f7083d5585d36777fa5bf0dab7978268225d42a9f772ea4d458bfb0"
            "5e7f7b3a780d2f6f09248daefb024fe4d4cfa4fb6b36feed7f335a6036a45de7"
            "28e6b2f11646f34c5f2eb0ed4a2d63cc2e135f54f06a4302a14917843f905500"
            "70af45c4f328c2f1a57fbf5836335e675fed35962780dc052f36d44a7755d79e"
            "75f066fb9cbdbe60a3786825e160eb7f7fd75d4a586d96549c5202e46d8dc4a4"
        ),
    }

    def _schedule(self):
        return self.kernel.front._gather(self.binding, self.labels, tile=32)

    @staticmethod
    def _layout(x):
        return (
            x.view(torch.int32)
            .reshape(-1, 4, 4)
            .transpose(1, 2)
            .contiguous()
            .view(torch.bfloat16)
            .view_as(x)
        )

    @torch.inference_mode()
    def _setup(self, part, step, layout):
        import hashlib

        ops = self.ops = importlib.import_module(self.kernel.__name__ + ".w3")
        m, k = (1024, 2048) if part == "up" else (2048, 512)
        rng = torch.Generator(device=self.device).manual_seed(self.seed)
        self.layout = layout
        self.w = self.kernel.trellis.Expert(
            (256, m, k), 3, 128, self.device, cyclic=True
        )
        for value in (self.w.low, self.w.high):
            value.random_(-32768, 32768, generator=rng)
        self.w.column.uniform_(0.25, 1.75, generator=rng)
        self.w.scale.uniform_(-0.25, 0.25, generator=rng)
        self.x = torch.randn(
            32 if k == 2048 else 256,
            k,
            device=self.device,
            dtype=torch.bfloat16,
            generator=rng,
        )
        self.x[:, 3::47] = -0.0
        self.packed = self._layout(self.x)
        codes = bytes.fromhex(self._choices[step])
        if len(codes) != 256 or any(
            len(set(codes[i : i + 8])) != 8 for i in range(0, 256, 8)
        ):
            raise ValueError("Expected eight distinct experts in each of 32 rows")
        self.labels = torch.tensor(
            list(codes), device=self.device, dtype=torch.int64
        ).view(32, 8)
        self.binding = self.kernel.front.qualify(self.x.device)
        if self.binding is None:
            raise RuntimeError("Missing GB10 binding")
        self.jobs = self._schedule()
        # Do not use unpacked data or the measured path as a source of labels.
        sha = hashlib.sha256(codes)
        for t in (
            self.x,
            self.w.low,
            self.w.high,
            self.w.scale,
            self.w.column,
            self.w.bias,
        ):
            sha.update(t.contiguous().view(torch.uint8).cpu().numpy())
        self.params = {
            "projection": part,
            "step": step,
            "layer": 17,
            "layout": layout,
            "experts": len(set(codes)),
            "inputs": sha.hexdigest(),
        }
        portable = self.w.reference()
        a = self.x.repeat_interleave(8, 0) if part == "up" else self.x
        expected = torch.cat(
            [
                torch.bmm(portable.index_select(0, ids), xs.unsqueeze(-1)).squeeze(-1)
                for ids, xs in zip(self.labels, a.split(8), strict=True)
            ]
        )
        del portable
        ops.transform(self.w)
        self.cols = ops.ColumnPlan([self.w]) if layout == "column" else None
        with self.kernel.front.observe() as calls:
            self._run()
        if calls != [f"w3_{layout}_tiles_{part}"]:
            raise RuntimeError("Unexpected W3 load path")
        _check_projection(self.out, expected)
        _check_projection(self._reference(), expected)

    @torch.inference_mode()
    def _apply(self, layout):
        context = self.ops.checks._CAPTURING
        mark = context.set(True)
        try:
            vectors = layout in ("column", "vector")
            with (
                self.kernel.front.w3_routes(layout == "planar"),
                self.kernel.front._column_tiles(
                    self.cols if layout == "column" else None
                ),
            ):
                return self.ops.project(
                    self.packed if vectors else self.x,
                    self.w,
                    self.labels,
                    self.jobs,
                    vectors=vectors,
                )
        finally:
            context.reset(mark)

    def _run(self):
        self.out = self._apply(self.layout)

    def _reference(self):
        return self._apply("ordinary")

    def setup_up0_planar(self):
        self._setup("up", 0, "planar")

    def setup_up0_vector(self):
        self._setup("up", 0, "vector")

    def setup_up0_column(self):
        self._setup("up", 0, "column")

    def setup_up248_planar(self):
        self._setup("up", 248, "planar")

    def setup_up248_vector(self):
        self._setup("up", 248, "vector")

    def setup_up248_column(self):
        self._setup("up", 248, "column")

    def setup_up510_planar(self):
        self._setup("up", 510, "planar")

    def setup_up510_vector(self):
        self._setup("up", 510, "vector")

    def setup_up510_column(self):
        self._setup("up", 510, "column")

    def setup_down0_planar(self):
        self._setup("down", 0, "planar")

    def setup_down0_vector(self):
        self._setup("down", 0, "vector")

    def setup_down0_column(self):
        self._setup("down", 0, "column")

    def setup_down248_planar(self):
        self._setup("down", 248, "planar")

    def setup_down248_vector(self):
        self._setup("down", 248, "vector")

    def setup_down248_column(self):
        self._setup("down", 248, "column")

    def setup_down510_planar(self):
        self._setup("down", 510, "planar")

    def setup_down510_vector(self):
        self._setup("down", 510, "vector")

    def setup_down510_column(self):
        self._setup("down", 510, "column")

    benchmark_up0_planar = _run
    benchmark_up0_vector = _run
    benchmark_up0_column = _run
    benchmark_up248_planar = _run
    benchmark_up248_vector = _run
    benchmark_up248_column = _run
    benchmark_up510_planar = _run
    benchmark_up510_vector = _run
    benchmark_up510_column = _run
    benchmark_down0_planar = _run
    benchmark_down0_vector = _run
    benchmark_down0_column = _run
    benchmark_down248_planar = _run
    benchmark_down248_vector = _run
    benchmark_down248_column = _run
    benchmark_down510_planar = _run
    benchmark_down510_vector = _run
    benchmark_down510_column = _run

    verify_up0_planar = _reference
    verify_up0_vector = _reference
    verify_up0_column = _reference
    verify_up248_planar = _reference
    verify_up248_vector = _reference
    verify_up248_column = _reference
    verify_up510_planar = _reference
    verify_up510_vector = _reference
    verify_up510_column = _reference
    verify_down0_planar = _reference
    verify_down0_vector = _reference
    verify_down0_column = _reference
    verify_down248_planar = _reference
    verify_down248_vector = _reference
    verify_down248_column = _reference
    verify_down510_planar = _reference
    verify_down510_vector = _reference
    verify_down510_column = _reference


class W3PromptTiles(Benchmark):
    """Reproduce sorted expert counts, without shipping model weights.

    The 256 counts are from Qwen4-35B-A3B W3 layer 17 (zero-based).
    Each length is a prefix of the same public-domain book input.
    Activations, packed codes and FP16 factors are synthetic. For a
    single-size benchmark remove whole runs only, keeping expert IDs
    and local lengths, so the reduction schedule does not change.
    """

    bitwise_verification = True
    cuda_graph = True
    seed = 1463
    _histograms: ClassVar[dict[int, str]] = {
        128: (
            "0000090000000000000001001400000000000200000000000500000000000000"
            "0b0016000a000000000000003900000000000300000001000000080000000300"
            "2400000004001000000000000000000019000000000000000000000001000000"
            "0000000000000000000000000000060000000000000000000000050000000100"
            "00000700000000000100000000000000010002000000040018000c0000000000"
            "0000000000000000000002001600000000000000000000000000000000000000"
            "0000030000000000020003000400000000000000000002000000000000000000"
            "0000010000000300000000000200000000000000000000000000000000000000"
            "0000020001000000010001001700020000000000000008002000000001000000"
            "18000700000001000000000000000200220000000700000001000a0000000000"
            "0000000002000000000001000000000000000000000000000000000001000100"
            "0000020026000000000004000000000006000000000000005f00000003000000"
            "29000300000000000000000009004500020019000000000001003c0009000000"
            "0200020000000e00000000000100010000000000000000000000000002000500"
            "0000010000000000000000001000000000000000080000000000000011000100"
            "07003c0005000300010000000000000000000100010000000500000001000000"
        ),
        512: (
            "00000b0000000000010001001c00060000000300000000000600000004000000"
            "0f002c0017000200000000001a01050000000500010001000000090000000300"
            "540000001a001000000000000000000058000100000001000000000001000000"
            "85000c0005000000010000000000060023000000000000000000230000001f00"
            "0500070000000300010000000b0000000800270000000a0081001b0000000000"
            "000000000000000000000e001900000000000000010036000000000000000000"
            "0000030000000000070007000e00000001000000020014000000060000000000"
            "0300070000000f00000001000300010000000000000000000000000002000000"
            "000007000500040004000100720005000700000000001f002800080006000300"
            "ce000d00000002000000000000000c0046000100070000001b000f0000000100"
            "1500000019000000000008000000010000000200000001000d00000001001300"
            "000002008401050002001200000002000d000000000000002b01020008000600"
            "4400050002000300010000000700700002004200000000000900530018000000"
            "13000a0000002d000000000002000d0000000000000000000700000004002600"
            "000000000000000009000100ce0001000000000032000000030000005b000e00"
            "070042010b00160001000000000000000c000100010000002600020006000200"
        ),
        2048: (
            "04001000000001000000030034002b000a0012000d0000000b0000000a000b00"
            "6900b200550008001100000052041300000019000400060000000a0000000500"
            "0f010200600015000000030000000000b200010000000d000100010011000000"
            "0501130018000900040000000600060069000000000001000200310011009e00"
            "1900080005000b000a000000310000002700030100003f0014023f0000000000"
            "0000000003000600040029002b0000000c0000000d00ec000000000006000000"
            "000003000000000027000e004d000d000c00040006005a000000210000000200"
            "02001300010048000000120003000b0003000000000000000000000016000000"
            "0000200005001c00800003001b0208001100000001007b00480029000f000500"
            "fa033500000017000100010000004f00010103001e00000070002a0004001700"
            "410000004800000000001e000500090000001400000006003e00020001005500"
            "0000170045063f000b008c0000000e004000000003000100eb04060021000500"
            "69010f0015000d0004000000080041010400c5000100000020005d0035000200"
            "24002600000035010100000004002c0015000000020000000b0000000e00eb00"
            "000001000400000014000100fe020b0000000000d5000500340001001a021f00"
            "070024053a00a2000d000000000000001a00010001000000930008000b000700"
        ),
    }

    @classmethod
    def _counts(cls, tokens, part, case):
        payload = bytes.fromhex(cls._histograms[tokens])
        counts = [
            int.from_bytes(payload[i : i + 2], "little")
            for i in range(0, len(payload), 2)
        ]
        if len(counts) != 256 or sum(counts) != tokens * 8 or max(counts) > tokens:
            raise ValueError("Invalid expert histogram")
        limit = 80 if part == "up" else 32
        lo, hi = {
            "short": (2, 16),
            "mid": (17, limit),
            "long": (limit + 1, tokens),
        }.get(case, (1, tokens))
        return [n if lo <= n <= hi else 0 for n in counts]

    @torch.inference_mode()
    def _setup(self, part, case, staged):
        import hashlib

        self.ops = importlib.import_module(self.kernel.__name__ + ".w3")
        dev = torch.empty(0, device=self.device).device
        self.binding = self.kernel.front.qualify(dev)
        if self.binding is None:
            raise RuntimeError("Expected the qualified GB10 prefill package")
        m, k = (1024, 2048) if part == "up" else (2048, 512)
        rng = torch.Generator(device=dev).manual_seed(self.seed)
        tokens = {"p128": 128, "p512": 512}.get(case, 2048)
        counts = self._counts(tokens, part, case)
        self.ids = torch.tensor(
            [i for i, n in enumerate(counts) for _ in range(n)],
            device=dev,
            dtype=torch.long,
        ).view(1, -1)
        rows = self.ids.numel()
        _, self.plan = self.kernel.kernels.schedule(self.ids)
        w = self.kernel.trellis.Expert((256, m, k), 3, 128, dev, cyclic=True)
        for codes in (w.low, w.high):
            codes.random_(-32768, 32768, generator=rng)
        w.column.uniform_(0.25, 1.75, generator=rng)
        w.scale.uniform_(-0.25, 0.25, generator=rng)
        self.x = torch.randn(rows, k, device=dev, dtype=torch.bfloat16, generator=rng)
        self.x[:, 3::47] = -0.0
        digest = hashlib.sha256()
        for t in (self.ids, self.x, w.low, w.high, w.scale, w.column, w.bias):
            digest.update(t.contiguous().view(torch.uint8).cpu().numpy())
        self.params = {
            "layer": 17,
            "projection": part,
            "tokens": tokens,
            "case": case,
            "staged": staged,
            "rows": rows,
            "experts": sum(n > 0 for n in counts),
            "input_sha256": digest.hexdigest(),
        }
        dense = w.reference()
        gold = F.grouped_mm(self.x, dense.transpose(1, 2), offs=self.plan[0])
        del dense
        self.w = self.ops.transform(w)
        self.staged = staged
        self.cols = self.ops.ColumnPlan([self.w]) if staged else None
        with self.kernel.front.observe() as hits:
            self._run()
        expected = []
        sizes = self.plan[2]
        for i, size in enumerate(("one", "short", "mid", "long")):
            plane = (0, 1, 2, 4)[i] + int(i > 1 and part == "down")
            if not sizes[plane] or (i == 0 and part == "down"):
                continue
            if staged and i:
                expected.append(f"w3_staged_{size}_{part}")
            elif i == 1:
                expected.append(f"w3_{part}")
            else:
                expected.append(f"w3_{size}_{part}")
        if hits != expected or not expected:
            raise RuntimeError(f"Unexpected W3 prompt launches {hits} for {expected}")
        _check_projection(self.out, gold)
        _check_projection(self._reference(), gold)

    @torch.inference_mode()
    def _apply(self, active):
        context = self.ops.checks._CAPTURING
        mark = context.set(True)
        front = self.kernel.front
        try:
            with (
                front.active(self.binding, self.ids),
                front.packed_prefill(active),
                front._staged_prefill(self.cols if active else None),
            ):
                return self.kernel.kernels.grouped(self.x, self.w, self.plan)
        finally:
            context.reset(mark)

    def _run(self):
        self.out = self._apply(True)

    def _reference(self):
        return self._apply(False)


def _prompt_case(part, case, staged):
    def setup(self):
        self._setup(part, case, staged)

    name = f"{part}_{case}" + ("_staged" if staged else "")
    setattr(W3PromptTiles, "setup_" + name, setup)
    setattr(W3PromptTiles, "benchmark_" + name, W3PromptTiles._run)
    setattr(W3PromptTiles, "verify_" + name, W3PromptTiles._reference)


for _part in ("up", "down"):
    for _case in ("short", "mid", "long", "all", "p512", "p128"):
        for _staged in (False, True):
            _prompt_case(_part, _case, _staged)


class Qwen4PromptMixer(Benchmark):
    """BF16 projection and four-channel merge without the model or tokenizer.

    Both paths start with the same down-projected input, normalized
    residual and optional injection logits. The HF result is the 2048-wide
    tensor. Check the four injection outputs separately at setup and in
    the graph replay tests. The reference uses eager PyTorch. The
    full-model comparison has a separate optimized baseline.
    """

    bitwise_verification = True
    cuda_graph = True
    seed = 5806
    lengths: ClassVar[tuple[int, ...]] = (514, 2132, 8241, 17475)

    @torch.inference_mode()
    def prepare(self, n, inject):
        import hashlib

        self.ops = importlib.import_module(self.kernel.__name__ + ".prompt_mix")

        def sample(*shape):
            return torch.randn(shape, device=self.device, dtype=torch.bfloat16)

        self.inner = sample(1, n, 256)
        self.weight = sample(8192, 256) * 0.035
        self.state = sample(1, n, 8192)
        self.inject = sample(1, n, 4) if inject else None
        self.state[:, 0].fill_(-0.0)
        self.state[:, 1].mul_(2.0**-126)
        self.inner[:, 2].zero_()
        self.inner[:, -1].fill_(1.0)
        self.binding = self.kernel.front.qualify(self.inner.device)
        if self.binding is None:
            raise RuntimeError("Expected a qualified GB10 prefill package")
        codes = (
            torch.arange(65536, device=self.device, dtype=torch.int32)
            .short()
            .view(torch.bfloat16)
        )
        self.tables = (None, codes.sigmoid(), 2 * (codes / 4).sigmoid())
        digest = hashlib.sha256()
        for x in (self.inner, self.weight, self.state, self.inject):
            if x is not None:
                digest.update(memoryview(x.view(torch.uint8).cpu().numpy()).cast("B"))
        self.params = {
            "tokens": n,
            "inject": inject,
            "channels": 4,
            "width": 2048,
            "inner": 256,
            "tile": 64 if n <= 2048 else 32,
            "input_sha256": digest.hexdigest(),
        }
        self._run()
        _check_projection(self.out, self._reference())
        if inject:
            _check_projection(self.factors, self.reference_factors)
        elif self.factors is not None:
            raise RuntimeError("The last mixer must not produce injection factors")

    @torch.inference_mode()
    def _run(self):
        self.out, self.factors = self.ops._run(
            self.binding, self.inner, self.weight, self.state, self.inject, self.tables
        )

    @torch.inference_mode()
    def _reference(self):
        gate = F.linear(self.inner, self.weight)
        product = (self.state * gate.sigmoid()).unflatten(-1, (4, 2048))
        acc = torch.zeros_like(product[:, :, 0], dtype=torch.float32)
        for channel in range(4):
            acc.add_(product[:, :, channel].float())
        self.reference_factors = (
            None if self.inject is None else 2 * (self.inject / 4).sigmoid()
        )
        return (acc * 0.25).bfloat16()


def _mixer_case(n, inject):
    def setup(self):
        self.prepare(n, inject)

    name = f"p{n}" + ("" if inject else "_last")
    setattr(Qwen4PromptMixer, "setup_" + name, setup)
    setattr(Qwen4PromptMixer, "benchmark_" + name, Qwen4PromptMixer._run)
    setattr(Qwen4PromptMixer, "verify_" + name, Qwen4PromptMixer._reference)


for _length in Qwen4PromptMixer.lengths:
    for _inject in (True, False):
        _mixer_case(_length, _inject)


class Qwen4LinkedBF16(Benchmark):
    """Compare lossless CUDA Rust panels for the same 128 verifier positions.

    Each side gets the entire projection, including input packing and
    concatenation. Both return one contiguous tensor. Check against 128
    ordinary single-row BF16 PyTorch calls per matrix during setup only.
    No checkpoint, cache, reference passes or CPU reads in timed graphs.
    """

    cuda_graph = True
    bitwise_verification = True
    seed = 741
    # Name, input width, output width, previous panel width
    shapes: ClassVar[tuple[tuple[str, int, int, int], ...]] = (
        ("joint", 2048, 12288, 32),
        ("query", 2048, 8192, 32),
        ("out", 4096, 2048, 16),
        ("vocab", 2048, 248320, 32),
    )

    @staticmethod
    def compare(x, y):
        if (
            x.dtype != torch.bfloat16
            or y.dtype != torch.bfloat16
            or x.shape != y.shape
            or x.device != y.device
            or x.data_ptr() == y.data_ptr()
            or not torch.equal(x.view(torch.int16), y.view(torch.int16))
        ):
            raise RuntimeError("Lossless projection bit mismatch")

    @torch.inference_mode()
    def prepare(self, part, linked):
        import hashlib

        if part not in {r[0] for r in self.shapes} or type(linked) is not bool:
            raise ValueError("Expected a fixed projection and boolean schedule")
        _, k, n, prev = next(r for r in self.shapes if r[0] == part)
        self.layer = importlib.import_module(self.kernel.__name__ + ".bf16_panel")
        self.linked = linked
        self.part = part
        self.prev = prev
        qkv = self.layer.qkv
        rng = torch.Generator(device=self.device).manual_seed(self.seed)

        def bf(*shape):
            return torch.randn(
                *shape, device=self.device, dtype=torch.bfloat16, generator=rng
            )

        self.x = bf(128, 1, k)
        self.x[0].zero_()
        self.x[31::32].fill_(-0.0)
        self.x[45] *= 2.0**-123
        self.x[96] *= 2.0**62
        device = self.x.device
        self.binding = qkv.qualify(device, projections=True)
        h = hashlib.sha256()

        def digest(x):
            # Stream the full 1 GB vocabulary in 16 MiB chunks.
            for v in x.view(-1).split(1 << 23):
                h.update(v.view(torch.uint8).cpu().numpy())

        digest(self.x)
        ops = []
        references = []
        for name in {
            "joint": ("in_proj_qkv", "in_proj_z"),
            "query": ("q_proj",),
            "out": ("o_proj",),
            "vocab": ("lm_head",),
        }[part]:
            if name == "lm_head":
                raw = bf(97, 2560, 2048)
                y = raw[:, ::173]
                y[..., ::128] = 2**22
                y[..., 1::128] = -(2**-27)
                weight = self.kernel.lossless.encode(raw)
                self.kernel.lanes.transform(weight)
                if not weight.literals.numel():
                    raise RuntimeError("Missing literal vocabulary rows")
            else:
                raw = bf(*qkv.EXTRA.get(name, qkv.QKV.shape))
                raw.view(-1, k)[::16, ::3] *= 2.0**-66
                cls = qkv.QKV if name == "in_proj_qkv" else qkv.Projection
                weight = cls(raw, self.binding)
                if not weight.tiles.literals.size(0) or not self.layer._tags(
                    weight.tiles
                ):
                    raise RuntimeError("Missing or invalid literal offsets")
            digest(raw)
            ops.append(self.layer.PackedLinear(weight))
            references.append(
                torch.cat([F.linear(row, raw.view(-1, k)) for row in self.x.split(1)])
            )
            del raw
        self.ops = tuple(ops)
        want = references[0] if len(ops) == 1 else torch.cat(references, dim=-1)
        if want.shape != (128, 1, n) or not torch.isfinite(want).all():
            raise RuntimeError("Unexpected Qwen4 reference")
        self.params = {
            "part": part,
            "input_width": k,
            "output_width": n,
            "positions": 128,
            "panels": 1 if linked else 128 // prev,
            "output_elements": 128 * n,
            "input_sha256": h.hexdigest(),
        }
        self.invoke()
        self.compare(self.out, want)
        self.compare(self.out, self.reference())

    def _project(self, linked):
        if self.part == "vocab":
            return self.layer.pairs.vocabulary(
                self.binding, self.ops[0], self.x.split(16), interleaved=linked
            )
        if linked:
            outputs = self.layer._project(self.binding, self.x, *self.ops)
        else:
            parts = [
                self.layer.qkv._apply(x.squeeze(1), *(op.packed for op in self.ops))
                for x in self.x.split(self.prev)
            ]
            outputs = tuple(
                torch.cat(rows).unsqueeze(1) for rows in zip(*parts, strict=True)
            )
        return torch.cat(outputs, dim=-1) if len(outputs) == 2 else outputs[0]

    @torch.inference_mode()
    def invoke(self):
        self.out = self._project(self.linked)

    @torch.inference_mode()
    def reference(self):
        return self._project(not self.linked)


def _linked_bf16_case(part, linked):
    def setup(self):
        self.prepare(part, linked)

    case = part + ("_linked" if linked else "_split")
    setattr(Qwen4LinkedBF16, "setup_" + case, setup)
    setattr(Qwen4LinkedBF16, "benchmark_" + case, Qwen4LinkedBF16.invoke)
    setattr(Qwen4LinkedBF16, "verify_" + case, Qwen4LinkedBF16.reference)


for _projection, *_widths in Qwen4LinkedBF16.shapes:
    for _linked in (False, True):
        _linked_bf16_case(_projection, _linked)


class Qwen4SharedExpert(Benchmark):
    """Bitwise comparison for one shared expert at 32, 64 and 128 positions.

    Include packing, gating and the full 256 router logits in the gate
    measurement. Down is a separate projection. Independent single-row
    cuBLAS calls are used only in setup, outside both timed graphs.
    """

    cuda_graph = True
    bitwise_verification = True
    seed = 741
    shapes: ClassVar[tuple[tuple[str, int, int, int], ...]] = (
        ("gate32", 2048, 768, 32),
        ("gate64", 2048, 768, 64),
        ("gate128", 2048, 768, 128),
        ("down32", 512, 2048, 32),
        ("down64", 512, 2048, 64),
        ("down128", 512, 2048, 128),
    )

    @torch.inference_mode()
    def prepare(self, part, linked):
        import hashlib
        from types import SimpleNamespace

        if (
            type(part) is not str
            or part not in {r[0] for r in self.shapes}
            or type(linked) is not bool
        ):
            raise ValueError("Expected a fixed shared projection and Boolean schedule")
        _, k, n, positions = next(r for r in self.shapes if r[0] == part)
        self.ops = importlib.import_module(self.kernel.__name__ + ".shared_panel")
        self.gate = k == 2048
        self.linked = linked
        rng = torch.Generator(device=self.device).manual_seed(self.seed + positions)

        def bf(*shape):
            return torch.randn(
                *shape, device=self.device, dtype=torch.bfloat16, generator=rng
            )

        self.x = bf(positions, k)
        self.x[::16].zero_()
        self.x[1::16] *= 2.0**-130
        self.x[2::16] *= 2.0**20
        raw = bf(1280 if self.gate else n, k) / 64
        binding = self.ops.gate_kv.qualify(self.x.device)
        if self.gate:
            raw[0].zero_()
            raw[4, 1::16] *= 2.0**16
            raw[-2] = raw[-1]
            self.tile = self.ops.gate_kv.Rows(raw, binding)
            if not self.ops.bf16_panel._tags(self.tile):
                raise RuntimeError("Invalid literal offsets")
            self.table = F.silu(
                torch.arange(65536, device=self.device, dtype=torch.int32)
                .short()
                .view(torch.bfloat16)
            )
            a, b, c = [_linear(self.x, w) for w in raw.split((512, 512, 256))]
            expected = torch.cat((F.silu(a) * b, c), dim=1)
        else:
            self.w = raw
            self.tile = SimpleNamespace(binding=binding)
            expected = _linear(self.x, raw)
        if expected.shape != (positions, n) or not torch.isfinite(expected).all():
            raise RuntimeError("Invalid reference")
        digest = hashlib.sha256()
        for t in (self.x, raw):
            digest.update(t.contiguous().view(torch.uint8).cpu().numpy().tobytes())
        self.params = {
            "part": part,
            "input_width": k,
            "output_width": n,
            "positions": positions,
            "panels": 1 if linked else positions // 16,
            "output_elements": positions * n,
            "input_sha256": digest.hexdigest(),
        }
        self.invoke()
        Qwen4LinkedBF16.compare(self.out, expected)
        Qwen4LinkedBF16.compare(self.out, self.reference())

    def _project(self, linked):
        if self.gate:
            if linked:
                values = self.ops._gate(self.tile, self.x, self.table)
            else:
                parts = [
                    self.tile.project(block, self.table) for block in self.x.split(16)
                ]
                values = tuple(torch.cat(col) for col in zip(*parts, strict=True))
            return torch.cat(values, dim=1)
        if linked:
            return self.ops._down(self.tile, self.x, self.w)
        return torch.cat(
            [
                self.ops.shared_down.project(self.tile.binding, block, self.w)
                for block in self.x.split(16)
            ]
        )

    @torch.inference_mode()
    def invoke(self):
        self.out = self._project(self.linked)

    @torch.inference_mode()
    def reference(self):
        return self._project(not self.linked)


def _shared_expert_case(part, linked):
    def setup(self):
        self.prepare(part, linked)

    case = part + ("_linked" if linked else "_split")
    setattr(Qwen4SharedExpert, "setup_" + case, setup)
    setattr(Qwen4SharedExpert, "benchmark_" + case, Qwen4SharedExpert.invoke)
    setattr(Qwen4SharedExpert, "verify_" + case, Qwen4SharedExpert.reference)


for _projection, *_widths in Qwen4SharedExpert.shapes:
    for _linked in (False, True):
        _shared_expert_case(_projection, _linked)


class Qwen4PLEPanel(Benchmark):
    """Compare split and packed BF16 key/value projections after n-gram lookup.

    Time input transposition. Pack the two immutable weights once at setup.
    The original one-token GEMVs are a third, independent check before timing.
    """

    cuda_graph = True
    bitwise_verification = True
    seed = 741
    shapes: ClassVar[tuple[tuple[str, int, int, int], ...]] = (
        ("ple32", 2048, 10240, 32),
        ("ple64", 2048, 10240, 64),
        ("ple128", 2048, 10240, 128),
        ("ple256", 2048, 10240, 256),
        ("ple512", 2048, 10240, 512),
    )

    @torch.inference_mode()
    def prepare(self, part, linked):
        import hashlib
        from types import SimpleNamespace

        if (
            type(part) is not str
            or part not in {r[0] for r in self.shapes}
            or type(linked) is not bool
        ):
            raise ValueError("Expected a PLE width and a Boolean schedule")
        _, k, n, positions = next(s for s in self.shapes if s[0] == part)
        p = importlib.import_module(self.kernel.__name__ + ".ple_panel")
        self.lex = importlib.import_module(self.kernel.__name__ + ".lexical")
        self.linked = linked
        rng = torch.Generator(device=self.device).manual_seed(self.seed + positions)

        def bf(*shape):
            return torch.randn(
                *shape, device=self.device, dtype=torch.bfloat16, generator=rng
            )

        self.x = bf(positions, 1, k)
        self.x[::16].zero_()
        self.x[1::16] *= 2.0**-130
        self.x[2::16] *= 2.0**20
        w = bf(n, k) / 64
        w[2].zero_()
        w[0, 2::16] *= 2.0**12
        w[8191] = w[8192]
        self.keys, self.values = w.split((8192, 2048))
        self.layer = SimpleNamespace(
            key_proj=SimpleNamespace(weight=self.keys),
            value_proj=SimpleNamespace(weight=self.values),
        )
        self.panel = p._Panel(self.layer, self.kernel.front.qualify(self.x.device))
        expected = torch.cat(
            [_linear(self.x, t) for t in (self.keys, self.values)], dim=-1
        )
        if expected.shape != (positions, 1, n) or not torch.isfinite(expected).all():
            raise RuntimeError("Invalid PLE reference")
        digest = hashlib.sha256()
        for z in (self.x, w):
            digest.update(z.contiguous().view(torch.uint8).cpu().numpy().tobytes())
        self.params = {
            "part": part,
            "input_width": k,
            "output_width": n,
            "positions": positions,
            "panels": 1 if linked else positions // 16,
            "output_elements": positions * n,
            "input_sha256": digest.hexdigest(),
        }
        self.invoke()
        Qwen4LinkedBF16.compare(self.out, expected)
        Qwen4LinkedBF16.compare(self.out, self.reference())

    def _project(self, linked):
        if linked:
            return self.panel.project(self.layer, self.x)
        return torch.cat(
            [self.lex.projections(x, self.keys, self.values) for x in self.x.split(16)]
        )

    @torch.inference_mode()
    def invoke(self):
        self.out = self._project(self.linked)

    @torch.inference_mode()
    def reference(self):
        return self._project(not self.linked)


def _ple_panel_case(part, linked):
    def setup(self):
        self.prepare(part, linked)

    case = part + ("_linked" if linked else "_split")
    setattr(Qwen4PLEPanel, "setup_" + case, setup)
    setattr(Qwen4PLEPanel, "benchmark_" + case, Qwen4PLEPanel.invoke)
    setattr(Qwen4PLEPanel, "verify_" + case, Qwen4PLEPanel.reference)


for _projection, *_widths in Qwen4PLEPanel.shapes:
    for _linked in (False, True):
        _ple_panel_case(_projection, _linked)


class Qwen4NarrowINT8(Benchmark):
    """Cross the original projection with the 1..8-row CUDA Rust path.

    Both graphs include activation packing. For QKV/Z they also include
    concatenation into a single result accepted by the HF benchmark API.
    Weights, dense references and private INT8 tables are prepared once.
    """

    cuda_graph = True
    bitwise_verification = True
    seed = 4317
    shapes: ClassVar[tuple[tuple[str, int, int, int], ...]] = tuple(
        (name + str(n), k, m, n)
        for name, k, m in (
            ("joint", 2048, 12288),
            ("query", 2048, 8192),
            ("output", 4096, 2048),
        )
        for n in range(1, 9)
    )

    @torch.inference_mode()
    def prepare(self, part, narrow):
        import hashlib

        if (
            type(part) is not str
            or part not in {r[0] for r in self.shapes}
            or type(narrow) is not bool
        ):
            raise ValueError(
                "Choose a fixed 1..8-row projection and a Boolean schedule"
            )
        _, k, m, n = next(s for s in self.shapes if s[0] == part)
        self.ops = importlib.import_module(self.kernel.__name__ + ".narrow_int8")
        signed = self.ops.signed
        self.narrow = narrow
        self.query = m == 8192
        shapes = (
            (signed.Q, signed.Z)
            if m == 12288
            else (signed.Q if self.query else signed.OUT,)
        )
        rng = torch.Generator(device=self.device).manual_seed(self.seed + n)
        self.x = torch.randn(
            n, 1, k, device=self.device, dtype=torch.bfloat16, generator=rng
        )
        self.x[:, 0, 7::16] *= 2.0**-80
        self.x[:, 0, 13::32].fill_(-0.0)
        if n >= 3:
            self.x[1].fill_(-0.0)
            self.x[-1] = self.x[0].neg()
        self.binding = self.kernel.front.qualify(self.x.device)
        digest = hashlib.sha256()

        def add(t):
            digest.update(t.contiguous().view(torch.uint8).cpu().numpy())

        add(self.x)
        dense = []
        self.tables = []
        for shape in shapes:
            w = signed.symmetric.Symmetric(shape, self.x.device)
            w.low.random_(-128, 128, generator=rng)
            w.scale.uniform_(0.0001, 0.03125, generator=rng)
            w.scale.view(torch.int16).flatten()[:5] = torch.tensor(
                [1, 1023, 1024, 1025, 0x7BFF], device=self.device, dtype=torch.int16
            )
            add(w.low)
            add(w.scale)
            dense.append(_linear(self.x, w.reference().view(-1, k)))
            signed.symmetric.transform(w, fragments=False)
            # The unspecialized target uses pairs for query and the two
            # short output shapes outside signed.PLANS.
            self.pair_baseline = self.query or not signed.supports(self.x)
            if self.pair_baseline:
                self.original = w
            self.tables.append(signed.Matrix(w, shape, self.x.device))
        gold = torch.cat(dense, dim=-1)
        self.params = {
            "part": part,
            "positions": n,
            "input_width": k,
            "output_width": m,
            "narrow": narrow,
            "output_elements": m * n,
            "input_sha256": digest.hexdigest(),
        }
        with self.kernel.front.observe() as calls:
            self.invoke()
        if narrow:
            key = ("z_" if len(shapes) == 2 else "") + f"nq_{k}_{n}"
            if calls != [key]:
                raise RuntimeError(f"Expected only {key}, got {calls}")
        if not torch.isfinite(gold).all() or gold.shape != (n, 1, m):
            raise RuntimeError("Invalid dense projection")
        _check_projection(self.out, gold)
        _check_projection(self.reference(), gold)

    def _project(self, narrow):
        if narrow:
            y = self.ops.project(self.binding, self.x, *self.tables)
        elif self.pair_baseline:
            y = self.ops.pairs.project(self.binding, self.x, self.original)
        else:
            y = self.ops.signed.project(self.binding, self.x, *self.tables)
        return torch.cat(y, dim=-1) if isinstance(y, tuple) else y

    @torch.inference_mode()
    def invoke(self):
        self.out = self._project(self.narrow)

    @torch.inference_mode()
    def reference(self):
        return self._project(not self.narrow)


def _narrow_projection_case(part, narrow):
    def setup(self):
        self.prepare(part, narrow)

    case = part + ("_narrow" if narrow else "_original")
    setattr(Qwen4NarrowINT8, "setup_" + case, setup)
    setattr(Qwen4NarrowINT8, "benchmark_" + case, Qwen4NarrowINT8.invoke)
    setattr(Qwen4NarrowINT8, "verify_" + case, Qwen4NarrowINT8.reference)


for _projection, *_widths in Qwen4NarrowINT8.shapes:
    for _narrow in (False, True):
        _narrow_projection_case(_projection, _narrow)


class _ExpertPrefill:
    """Run a BF16 routed expert layer after scheduling, without checkpoint files.

    Layer 17 counts are from real BF16 prompts. Expert assignments within
    tokens are synthetic. Both paths receive identical sorted indices,
    six job lists, activations, gates, and lossless exponent planes.
    Compare the complete layer before timing and on changed-input replay.
    """

    bitwise_verification = True
    seed = 741
    counts: ClassVar[dict[int, str]] = {
        38: (
            "000000000000000000000100000001000000000001000000090000000000000000000000"
            "000000000000000000000300000001000000000000000700000001001a00020000000b00"
            "000000000000020000000000000001000000000002000000000001000000000000000000"
            "00000000000000000000000000000000000000000a000100030000000000060000000000"
            "000000000000000000000200000000000000000000000000000000001b00000004000100"
            "000000000000000000000000020001000000000002000500030000000000010001000100"
            "000000000000000002000000000000000000000001000400000000000100000000000000"
            "000003000000000002000100000000000100080001000000000000001500010001000000"
            "000002000000010000000000000000000000000000000000020001000000020000000800"
            "000000000000050000000000000002000000000000000000000005000000010000000000"
            "000000000100000000000000000002000000000000000100000000000000000000000000"
            "02000000010002000000000000001e000000000000000700000000000000000000000000"
            "000000000000000003000300000012000000040001000000000002000000010000000000"
            "000000000000000000000000030000000000010000000000000003000000000001000000"
            "0100000000000200"
        ),
        2045: (
            "030006000000050086000d0014000c0006001600f5041100840039000300a20002005100"
            "3e020200000000000d00000000008b00190005000000140000006800a900050062033800"
            "00000000020002000100020001000b000f00b8006c017c01000043000600000001000500"
            "000009000500040057002000d6030000000006000000080004001900020011004a000000"
            "2d0000004f006d000a0044000000d0001000320000000e00150000007900050000000100"
            "0d00380000000100be00040007000200170004000d00030007000c000100080001002400"
            "00000c000a00050006008600000006008b000400010003000c0000000000000000002500"
            "38000700000000000e000e00000006008200090004001a00030000002501020000001700"
            "0100380000006a00020000000000470000000000040029001e000f00a2000e000d000200"
            "4a040000000007000200550000004a000000020000000f000500bf008b02e6000f000000"
            "010000000e00030001000000f200660001001a01000029012200520000000c0012000100"
            "07001c0000004801180000000900c3000700000000001f0000001d000d005e0015004301"
            "6a00000015002b007e008701020042000200fe013600070002000a008200270101000000"
            "8e0000000100050000000100060001004d0100000200cc00000006000000010001000000"
            "01001a00d6010100"
        ),
        8154: (
            "230014000000d904c400c903f20236002000170401058a0468022a000400ed0002002000"
            "5a0209002f0029000f0002000200bf02350007000000280001007a017d023700f1011400"
            "050000002000010007009e0000008400ad006f00820004000800010108002a0007000000"
            "0000e3000b00000013004b007f012105000089004e0c3f00100042005e0a00003000fb00"
            "d3000500040053020d008d000000910001003300070069000000080070001900ed000100"
            "30006e00150004002e00000001000300560001007602e800230089002000f20012006f01"
            "04006e00220001002700ee0301001f000000120025005e00030000008002000000008301"
            "58000900000050040a00b90005000b001a0a2e004100ef00740125002f018a0077054000"
            "0000d0010000ac03a9001d00000078010101f305160039009801030600006c003600e300"
            "ff0800001400da024f00c50414003b006e0102000b00bc00010038016503cd0010001600"
            "0800ab010c001100e2040000a0010700620426000a00d10146003701e100000014000000"
            "01002b002600c6013c000000bb01bc00cc0000002001890000001100210000000600b300"
            "d70f83042a000200ea000500f700130020006500910000000300bb015100d70000004c00"
            "dd01000023000000d5002d0003000100ae0e05004d008c00000034004d001d0001000000"
            "3600000092035d01"
        ),
        8195: (
            "3e00120000000300d5015101300040001000aa00c3183b00e10366000d00db010900f401"
            "ca0c040001000000510006000000270434005f000000100000002402aa000500ff0b5300"
            "0000000002000200040003000000160011006904ba0377030300a6002800000037002b00"
            "00001300050002008b001f0093140000000017000100060015002d0001001e00b6000100"
            "400000004001ab038d0079000000700844026a00000011009a00060093000a0002000800"
            "1e00e50000000100a7012600080003001d002000150008003d000e00040015000700c000"
            "01001a002400060005004c010000060035023400120002000f0000000d0000000000bb00"
            "370012000000000056001d0001001a00d600b90006006b0008000d004002020000003800"
            "0e00b1010000ef04220000000500a700130010001200380031001a007a0114002d000100"
            "b2110000000007000900910100001701000002000c00a1001100ee01010a4a02d7000000"
            "010000003f001f0008000000ae05d40112000a030100ca016f02050200000c0020000300"
            "07000d0200008d087a000000b90050010500000000002100000046001f005c002f002306"
            "90020a0053005800a1005504030043000f0032026d003700020040009e00bc0105000900"
            "bd000000010048000000030006008d00d10900002f00d101000008000c0001000d000000"
            "0000640045040a00"
        ),
        16676: (
            "4f00150000008705dc04cb087306bb001e00150ba009f105500840000400050206006700"
            "130609004a0927001a0001000300690a6200260000006e000100fd029e02b3003a033800"
            "20010000230004000800af000000a400aa008400bb00040071002c053c0034001d000000"
            "00005504320000001b0094001604080500001d01f80d98001a0047005a0f00007000fe00"
            "c50905000500c6071200f50000008603020092030a00670001000b00ce001f0028010b00"
            "3c00f6021c00f5003a00000004001b00b0000100f1054002640026013a0038011400d501"
            "06009900650001003900390501002d00010017004e00740004000000ca0500000000e401"
            "c10708000000a2050b000101060059004c1334025a009c0392033400fe02cd0045066a00"
            "01008d0200009b0d3d0221000000500210029f06f808510031030b0700008a000a01fa00"
            "09150000150002039b00e40540008901fe02010014000a0306000a0242045e0115001a00"
            "0600b10114001900bf050000340255002f084f000900d402f80036031801010015010000"
            "0d004e00cc002c063b0000001e063a0141010500f0011201000057003b0001000a003e02"
            "2a1fb105370037003c011100ff0015005800af000f01000004003004b90078010000b701"
            "7008000021000000d6005700040001008618070089001905000033006300440019000000"
            "70000000d4048701"
        ),
    }

    @classmethod
    def histogram(cls, n):
        if type(n) is not int or n not in cls.counts:
            raise ValueError("Expected a measured prompt length")
        raw = bytes.fromhex(cls.counts[n])
        counts = [
            int.from_bytes(raw[i : i + 2], "little") for i in range(0, len(raw), 2)
        ]
        if len(raw) != 512 or max(counts) > n or sum(counts) != n * 8:
            raise ValueError("Invalid BF16 routing counts")
        return counts

    @torch.inference_mode()
    def prepare(self, n, staged):
        import hashlib

        counts = self.histogram(n)
        if type(staged) is not bool:
            raise ValueError("Use a boolean schedule")
        self.stage = importlib.import_module(self.kernel.__name__ + ".exponent_stage")
        dev = torch.empty(0, device=self.device).device
        self.binding = self.stage.exponent.qualify(dev)
        rng = torch.Generator(device=dev).manual_seed(self.seed + n)
        self.staged = staged
        self.restore = n > 8192
        routing = torch.tensor(
            [j for j, c in enumerate(counts) for _ in range(c)], device=dev
        )
        # A run has at most n labels. Striding by n avoids duplicate
        # experts within a token. Shuffle the token dimension once.
        self.ids = (
            routing.view(8, n)
            .T[torch.randperm(n, device=dev, generator=rng)]
            .contiguous()
        )
        self.index, self.plan = (
            self.kernel.kernels._extended_schedule(self.ids)
            if self.restore
            else self.kernel.kernels.schedule(self.ids, checked=True)
        )

        def sample(*shape):
            return torch.randn(shape, dtype=torch.bfloat16, device=dev, generator=rng)

        self.x = sample(n, 2048)
        self.gates = sample(n, 8).softmax(-1)
        self.x[0].zero_()
        self.x[1] *= 2**-126
        self.x[::19, ::32] = -0.0
        self.table = F.silu(
            torch.arange(65536, device=dev).short().view(torch.bfloat16)
        )
        digest = hashlib.sha256()

        def hash_tensor(t):
            digest.update(t.contiguous().view(torch.uint8).cpu().numpy())

        for z in (self.x, self.ids, self.gates, self.index):
            hash_tensor(z)

        def build(m, k):
            # Expand eight distinct sources with 32 distinct BF16 scales.
            # Hash all factors before expansion. All 256 packed experts have
            # independent storage and actual kernel strides.
            bank = sample(8, m, k) / 32
            bank[::2, 0].zero_()
            bank[1::2, 3, ::32] *= 2.0**10
            gain = (1 + torch.arange(32, device=dev, dtype=torch.bfloat16) / 64).view(
                32, 1, 1, 1
            )
            hash_tensor(bank)
            hash_tensor(gain)
            return self.stage.exponent.Exponents(
                (bank * gain).view(256, m, k), self.binding
            )

        self.up = build(1024, 2048)
        self.down = build(2048, 512)
        self.params = {
            "tokens": n,
            "rows": 8 * n,
            "layer": 17,
            "experts": sum(c > 0 for c in counts),
            "staged": staged,
            "output_elements": n * 2048,
            "input_sha256": digest.hexdigest(),
        }
        self.invoke()
        compare = Qwen4LinkedBF16.compare
        gold = self._old(True)
        if not torch.isfinite(gold).all():
            raise RuntimeError("Invalid BF16 expert reference")
        compare(self.out, gold)
        compare(self.reference(), gold)

    def _old(self, restore):
        def apply(x, w):
            if restore:
                return F.grouped_mm(x, w.restore().transpose(1, 2), offs=self.plan[0])
            return w.grouped(x, self.plan)

        front = self.kernel.front
        full, inv = front._fanout(self.binding, self.x, self.index)
        z = apply(full, self.up)
        del full
        a, b = z.chunk(2, dim=-1)
        y = F.silu(a) * b
        del a, b, z
        return front._reduce(self.binding, apply(y, self.down), self.gates, inv)

    def _fast(self):
        inv = self.stage._inverse(self.binding, self.index)
        args = (self.index, self.plan, self.table)
        y = self.stage._project(self.binding, self.x, self.up, *args)
        z = self.stage._project(self.binding, y, self.down, *args)
        return self.kernel.front._reduce(self.binding, z, self.gates, inv)

    @torch.inference_mode()
    def invoke(self):
        self.out = self._fast() if self.staged else self._old(self.restore)

    @torch.inference_mode()
    def reference(self):
        return self._old(self.restore) if self.staged else self._fast()


class Qwen4PrefillExperts(_ExpertPrefill, Benchmark):
    """Graph capture for the two device-only schedules."""

    cuda_graph = True


class Qwen4ExtendedExperts(_ExpertPrefill, Benchmark):
    """The native grouped_mm path at >8192 tokens needs a host copy.

    Time both schedules eagerly here. Direct tests separately replay
    the CUDA Rust implementation against a fresh native result.
    """

    cuda_graph = False


def _lossless_prompt(n, staged):
    def setup(self):
        self.prepare(n, staged)

    tag = f"p{n}" + ("_staged" if staged else "_original")
    target = Qwen4ExtendedExperts if n > 8192 else Qwen4PrefillExperts
    setattr(target, "setup_" + tag, setup)
    setattr(target, "benchmark_" + tag, target.invoke)
    setattr(target, "verify_" + tag, target.reference)


for _tokens in Qwen4PrefillExperts.counts:
    for _staged in (True, False):
        _lossless_prompt(_tokens, _staged)


class Qwen4ExpertJobs(Benchmark):
    """Produce exactly the compact 32-slot schedule for a linked verifier.

    Synthetic top-eight labels. No model weights or activation transpose.
    Check the integer output, including every inactive slot, against a
    first-occurrence CPU oracle before timing either GPU implementation.
    """

    seed = 741
    cuda_graph = True
    bitwise_verification = True

    @staticmethod
    def labels(n, pattern):
        if (
            type(n) is not int
            or n not in (256, 512, 1024)
            or pattern not in ("spread", "common")
        ):
            raise ValueError("Expected a wide verifier and a known label distribution")
        if pattern == "common":
            return [
                [0, 1, 2, 3, *(4 + (11 * i + 7 * j) % 252 for j in range(4))]
                for i in range(n)
            ]
        return [
            [((8 * i + j) * 73 + 3 * i * i) % 256 for j in range(8)] for i in range(n)
        ]

    @staticmethod
    def table(rows):
        jobs = []
        active = {}
        for i, token in enumerate(rows):
            for j, e in enumerate(token):
                if e not in active:
                    job = [e]
                    jobs.append(job)
                    active[e] = job
                active[e].append(i * 8 + j)
                if len(active[e]) == 33:
                    del active[e]
        size = 248 + len(rows) // 4
        if len(jobs) > size:
            raise ValueError("Job bound exceeded")
        jobs.extend([] for _ in range(size - len(jobs)))
        return [job + [-1] * (33 - len(job)) for job in jobs]

    @torch.inference_mode()
    def prepare(self, n, pattern, ranked):
        import hashlib

        rows = self.labels(n, pattern)
        if type(ranked) is not bool:
            raise ValueError("Use a boolean route selection")
        self.x = torch.tensor(rows, device=self.device, dtype=torch.int64)
        self.routes = importlib.import_module(self.kernel.__name__ + ".ranked_routes")
        self.binding = self.kernel.front.qualify(self.x.device)
        self.ranked = ranked
        expected = self.table(rows)
        gold = torch.tensor(expected, dtype=torch.int32, device=self.device)
        self.params = {
            "tokens": n,
            "slots": n * 8,
            "pattern": pattern,
            "jobs": sum(job[0] >= 0 for job in expected),
            "ranked": ranked,
            "output_elements": gold.numel(),
            "input_sha256": hashlib.sha256(
                bytes(v for row in rows for v in row)
            ).hexdigest(),
        }
        self.invoke()
        if not torch.equal(self.out, gold) or not torch.equal(self.reference(), gold):
            raise RuntimeError("Changed compact labels, order or padding")

    def _compute(self, ranked):
        if ranked:
            return self.routes._project(self.binding, self.x, None)[0]
        front = self.kernel.front
        return front._compact(
            self.binding, front._gather(self.binding, self.x, tile=32)
        )

    @torch.inference_mode()
    def invoke(self):
        self.out = self._compute(self.ranked)

    @torch.inference_mode()
    def reference(self):
        return self._compute(not self.ranked)


def _job_case(n, pattern, ranked):
    def setup(self):
        self.prepare(n, pattern, ranked)

    tag = f"g{n}_{pattern}" + ("_ranked" if ranked else "_original")
    setattr(Qwen4ExpertJobs, "setup_" + tag, setup)
    setattr(Qwen4ExpertJobs, "benchmark_" + tag, Qwen4ExpertJobs.invoke)
    setattr(Qwen4ExpertJobs, "verify_" + tag, Qwen4ExpertJobs.reference)


for _size in (256, 512, 1024):
    for _distribution in ("spread", "common"):
        for _ranked in (False, True):
            _job_case(_size, _distribution, _ranked)


class Qwen4SignDecode(Benchmark):
    """One or sixteen independent eight-route calls, never a batched prompt.

    Synthetic canonical words span the seven tag bits and both signs of
    zero. Each group selects eight different experts. Replays either reuse
    one group or traverse a larger working set. The latter includes one
    output stack, identical across implementations. No checkpoint needed.
    """

    bitwise_verification = True
    cuda_graph = True
    seed = 8219

    @torch.inference_mode()
    def _setup(self, bits, up, groups, policy):
        import hashlib

        self.tables = importlib.import_module(self.kernel.__name__ + ".lane_tables")
        m, k = (1024, 2048) if up else (2048, 512)
        dev = self.device
        e = groups * 8
        gen = torch.Generator(device=dev).manual_seed(self.seed)
        # An exact sign mirror per adjacent pair of rows, including 0.
        a = torch.arange(64 << bits, device=dev).view(64, -1)
        first = ((a - 64) / 1024).bfloat16()
        levels = torch.stack((first, -first), 1).reshape(128, -1)
        raw = torch.randint(
            -(1 << 31),
            1 << 31,
            (e, m, k // 8),
            dtype=torch.int32,
            device=dev,
            generator=gen,
        )
        raw &= 0x3BBBBBBB if bits == 2 else 0x7FFFFFFF
        enc = self.tables.Encoder(levels, walsh=True, sign128=True)
        self.op = enc.pack(raw)
        self.x = torch.randn(
            groups if up else e, k, dtype=torch.bfloat16, device=dev, generator=gen
        )
        labels = torch.randperm(e, device=dev, generator=gen)
        self.inputs = list(
            zip(self.x.chunk(groups), labels.view(groups, 8).split(1), strict=True)
        )
        self.up = up
        self.policy = policy
        ref = self.tables.reference(raw, levels, walsh=True, sign128=True)
        self.ref = ref.index_select(0, labels)
        del ref
        h = hashlib.sha256()
        for value in (self.x, labels, levels, raw):
            h.update(value.contiguous().view(torch.uint8).cpu().numpy())
        expected = self._reference()
        side = "up" if up else "down"
        mode = "" if policy == "canonical" else "_" + policy
        key = f"sign128_{8 * bits + 7}{mode}_{side}"
        self.params = {
            "groups": groups,
            "bits": bits,
            "up": up,
            "policy": policy,
            "bytes": self.op.low.nbytes + self.op.table.nbytes,
            "inputs_sha256": h.hexdigest(),
            "reference_sha256": hashlib.sha256(
                expected.contiguous().view(torch.uint8).cpu().numpy()
            ).hexdigest(),
            "entry": key,
        }
        with self.kernel.front.observe() as calls:
            self._run()
        if calls != [key] * groups:
            raise RuntimeError(f"Expected {groups} calls to {key}, got {calls}")
        _check_projection(self.out, expected)

    @torch.inference_mode()
    def _reference(self):
        x = self.x.repeat_interleave(8, dim=0) if self.up else self.x
        return (
            torch.bmm(self.ref, x.unsqueeze(-1))
            .squeeze(-1)
            .view(-1, 8, self.ref.size(1))
        )

    @torch.inference_mode()
    def _run(self):
        context = self.kernel.checks._CAPTURING
        token = context.set(torch.cuda.is_current_stream_capturing())
        try:
            with self.tables.single_route_tables(self.policy == "token"):
                rows = [
                    self.op.project(x, labels, stream=self.policy == "stream")
                    for x, labels in self.inputs
                ]
            self.out = rows[0].unsqueeze(0) if len(rows) == 1 else torch.stack(rows)
        finally:
            context.reset(token)

    def setup_up2_repeat_canonical(self):
        self._setup(2, True, 1, "canonical")

    benchmark_up2_repeat_canonical = _run
    verify_up2_repeat_canonical = _reference

    def setup_up2_repeat_stream(self):
        self._setup(2, True, 1, "stream")

    benchmark_up2_repeat_stream = _run
    verify_up2_repeat_stream = _reference

    def setup_up2_repeat_token(self):
        self._setup(2, True, 1, "token")

    benchmark_up2_repeat_token = _run
    verify_up2_repeat_token = _reference

    def setup_up2_rotate_canonical(self):
        self._setup(2, True, 16, "canonical")

    benchmark_up2_rotate_canonical = _run
    verify_up2_rotate_canonical = _reference

    def setup_up2_rotate_stream(self):
        self._setup(2, True, 16, "stream")

    benchmark_up2_rotate_stream = _run
    verify_up2_rotate_stream = _reference

    def setup_up2_rotate_token(self):
        self._setup(2, True, 16, "token")

    benchmark_up2_rotate_token = _run
    verify_up2_rotate_token = _reference

    def setup_up3_repeat_canonical(self):
        self._setup(3, True, 1, "canonical")

    benchmark_up3_repeat_canonical = _run
    verify_up3_repeat_canonical = _reference

    def setup_up3_repeat_stream(self):
        self._setup(3, True, 1, "stream")

    benchmark_up3_repeat_stream = _run
    verify_up3_repeat_stream = _reference

    def setup_up3_repeat_token(self):
        self._setup(3, True, 1, "token")

    benchmark_up3_repeat_token = _run
    verify_up3_repeat_token = _reference

    def setup_up3_rotate_canonical(self):
        self._setup(3, True, 16, "canonical")

    benchmark_up3_rotate_canonical = _run
    verify_up3_rotate_canonical = _reference

    def setup_up3_rotate_stream(self):
        self._setup(3, True, 16, "stream")

    benchmark_up3_rotate_stream = _run
    verify_up3_rotate_stream = _reference

    def setup_up3_rotate_token(self):
        self._setup(3, True, 16, "token")

    benchmark_up3_rotate_token = _run
    verify_up3_rotate_token = _reference

    def setup_down2_repeat_canonical(self):
        self._setup(2, False, 1, "canonical")

    benchmark_down2_repeat_canonical = _run
    verify_down2_repeat_canonical = _reference

    def setup_down2_repeat_stream(self):
        self._setup(2, False, 1, "stream")

    benchmark_down2_repeat_stream = _run
    verify_down2_repeat_stream = _reference

    def setup_down2_repeat_token(self):
        self._setup(2, False, 1, "token")

    benchmark_down2_repeat_token = _run
    verify_down2_repeat_token = _reference

    def setup_down2_rotate_canonical(self):
        self._setup(2, False, 16, "canonical")

    benchmark_down2_rotate_canonical = _run
    verify_down2_rotate_canonical = _reference

    def setup_down2_rotate_stream(self):
        self._setup(2, False, 16, "stream")

    benchmark_down2_rotate_stream = _run
    verify_down2_rotate_stream = _reference

    def setup_down2_rotate_token(self):
        self._setup(2, False, 16, "token")

    benchmark_down2_rotate_token = _run
    verify_down2_rotate_token = _reference

    def setup_down3_repeat_canonical(self):
        self._setup(3, False, 1, "canonical")

    benchmark_down3_repeat_canonical = _run
    verify_down3_repeat_canonical = _reference

    def setup_down3_repeat_stream(self):
        self._setup(3, False, 1, "stream")

    benchmark_down3_repeat_stream = _run
    verify_down3_repeat_stream = _reference

    def setup_down3_repeat_token(self):
        self._setup(3, False, 1, "token")

    benchmark_down3_repeat_token = _run
    verify_down3_repeat_token = _reference

    def setup_down3_rotate_canonical(self):
        self._setup(3, False, 16, "canonical")

    benchmark_down3_rotate_canonical = _run
    verify_down3_rotate_canonical = _reference

    def setup_down3_rotate_stream(self):
        self._setup(3, False, 16, "stream")

    benchmark_down3_rotate_stream = _run
    verify_down3_rotate_stream = _reference

    def setup_down3_rotate_token(self):
        self._setup(3, False, 16, "token")

    benchmark_down3_rotate_token = _run
    verify_down3_rotate_token = _reference


class Qwen4SignedVerifier(Benchmark):
    """Verify a full expert pair with controlled overlap, no downloaded model.

    Each row has eight distinct expert IDs. The next row either rotates
    those same eight IDs, shares four with its neighbour, or uses eight new
    IDs. Count a second job after eight occurrences of an expert. Both
    paths return all pre-mix BF16 slots in original top-k order.

    The single-token workloads reuse eight experts on every replay or
    visit all 256 in 32 calls. Test two identical sets of weights with
    different tag layouts, and three decoders of the five-panel layout.
    """

    bitwise_verification = True
    cuda_graph = True
    seed = 19741

    @torch.inference_mode()
    def _setup(self, profile, n, step, group, *, token_policy=None):
        import hashlib

        name = self.kernel.__name__
        fixed = importlib.import_module(name + ".signed_tables")
        self.moe = importlib.import_module(name + ".moe")
        self.tables = fixed.lane_tables
        self.n = n
        self.group = group
        dev = torch.empty((), device=self.device).device
        self.binding = self.kernel.front.qualify(dev)
        g = torch.Generator(device=dev).manual_seed(self.seed)
        self.token_policy = token_policy
        self.token_warps = (8, 8) if profile == "dual84" else (4, 8)
        quint = profile == "quint84"
        dual = quint or profile == "dual84"
        striped = dual or profile == "stripe84"
        packet = striped or profile == "walsh84"
        lut = fixed.levels("walsh84" if striped else profile, dev)
        scale_hash = hashlib.sha256()
        if dual:
            # The second bank uses the next pair of mirrored rows. Wrap
            # after pair 41. Reuse the same activations, routes, packets
            # and multipliers as stripe84, with distinct reconstruction.
            # levels() pads the 84 live rows to 128 for the encoder.
            # Rotate only real rows. Pair 41 wraps to 0, never padding.
            shifted = torch.cat((lut[2:84], lut[:2], lut[84:]), dim=0)
            table = torch.cat((lut, shifted), dim=1)
            banks = table[:84:2].contiguous()
            bank_hash = hashlib.sha256(banks.view(torch.uint8).cpu().numpy())
        enc = self.tables.Encoder(lut, walsh=packet, sign128=True)
        self.silu = F.silu(torch.arange(65536, device=dev).short().view(torch.bfloat16))
        self.x = torch.randn(n, 2048, dtype=torch.bfloat16, device=dev, generator=g)
        permutation = torch.randperm(8 * n, device=dev, generator=g)
        ranks = torch.arange(n, device=dev).view(-1, 1)
        offsets = (torch.arange(8, device=dev) + ranks) % 8
        self.ids = permutation[offsets + step * ranks]
        slots = self.ids.flatten()
        counts = torch.bincount(slots, minlength=8 * n)
        jobs = int(((counts + 7) // 8).sum().item())
        if (
            step == 0
            and jobs != 8 * ((n + 7) // 8)
            or step != 0
            and jobs != 8 + step * (n - 1)
        ):
            raise RuntimeError("Wrong overlap")
        h = hashlib.sha256()

        def digest(x):
            h.update(x.contiguous().view(torch.uint8).cpu().numpy())

        for x in (lut, self.x, self.ids):
            digest(x)

        def weights(m, k):
            # Independent selectors and valid seven-bit tags. Deposit the
            # seven bits in their canonical positions before transposition.
            shape = (8 * n, m, k // 8)
            raw = torch.randint(
                0, 1 << 31, shape, dtype=torch.int64, device=dev, generator=g
            ).int()
            raw &= 0x33333333 if packet else 0x77777777
            t = torch.randint(
                0,
                84 if packet else 128,
                shape,
                dtype=torch.int32,
                device=dev,
                generator=g,
            )
            for i in range(7):
                raw |= ((t >> i) & 1) << (4 * i + 3)
            digest(raw)
            op = None if quint else enc.pack(raw, radix84=packet)
            expected = self.tables.reference(
                raw | 0x44440000 if dual else raw,
                table if dual else lut,
                walsh=packet,
                sign128=True,
            )
            if striped:
                # Reuse the original unscaled random stream. Sweep all scale
                # bytes without consuming another sample from the generator.
                size = 8 * n * (m // 128)
                indices = torch.arange(size, device=dev)
                codes = (
                    ((indices * 131 + self.seed + m // 128) % 256)
                    .to(torch.uint8)
                    .view(8 * n, m // 128)
                )
                scale_hash.update(codes.cpu().numpy())
                if quint:
                    op = self.tables.quintets(raw, codes, banks)
                elif dual:
                    op = self.tables.dual_stripes(op, codes, banks)
                else:
                    op = self.tables.scale_stripes(op, codes)
                scale = (codes.to(torch.int16) + 0x3F00).view(torch.bfloat16)
                factors = scale.repeat_interleave(128, dim=1).unsqueeze(-1)
                expected = (expected.float() * factors.float()).bfloat16()
            return op, expected.index_select(0, slots)

        self.up, self.a = weights(1024, 2048)
        self.down, self.b = weights(2048, 512)
        gold = self.reference()
        with self.kernel.front.observe() as calls:
            self.invoke()
        family = profile if striped else ("radix84" if packet else "sign128_31")
        expected = family + ("_vector" if group else "")
        route = (["gather_vectors"] if group else []) + [
            expected + "_" + side for side in ("up", "down")
        ]
        if token_policy is not None:
            route = [
                family + "_" + token_policy + "_" + side for side in ("up", "down")
            ] * n
        if calls != route:
            raise RuntimeError(f"Wrong kernel path {calls}")
        _check_projection(self.out, gold)
        self.params = {
            "profile": profile,
            "n": n,
            "stride": step,
            "group": group,
            "jobs": jobs,
            "inputs_sha256": h.hexdigest(),
            "reference_sha256": hashlib.sha256(
                gold.contiguous().view(torch.uint8).cpu().numpy()
            ).hexdigest(),
            "projection_bytes": self.up.low.nbytes + self.down.low.nbytes,
        }
        if striped:
            self.params.update(
                source_sha256=h.hexdigest(),
                scales_sha256=scale_hash.hexdigest(),
                inputs_sha256=hashlib.sha256(
                    h.digest() + scale_hash.digest()
                ).hexdigest(),
                scale_bytes=8 * n * (8 + 16),
            )
        if token_policy is not None:
            self.params.update(token_policy=token_policy, warps=list(self.token_warps))
        if dual:
            self.params.update(
                banks_sha256=bank_hash.hexdigest(),
                inputs_sha256=hashlib.sha256(
                    h.digest() + scale_hash.digest() + bank_hash.digest()
                ).hexdigest(),
                bank_bytes=2 * banks.nbytes,
            )

    @torch.inference_mode()
    def _single_rows(self):
        # One call per token to exercise the exact decoder path. Keep
        # concatenation in all rotated runs and out of all single runs.
        outputs = []
        with (
            self.tables.single_route_tables(),
            self.tables.quint_warps(token=self.token_warps),
            self.tables.quint_digits(self.token_policy),
        ):
            for x, ids in zip(self.x.split(1), self.ids.split(1), strict=True):
                z = self.up.project(x, ids)
                mid = x.new_empty((8, 512))
                self.moe._activate[(32,)](
                    z, self.silu, mid, None, VECTORS=False, num_warps=1
                )
                outputs.append(self.down.project(mid, ids))
        self.out = torch.cat(outputs, dim=0) if self.n > 1 else outputs[0]

    @torch.inference_mode()
    def reference(self):
        x = self.x.repeat_interleave(8, dim=0)
        z = torch.bmm(self.a, x.unsqueeze(-1)).squeeze(-1)
        gate, value = z.chunk(2, dim=-1)
        return torch.bmm(self.b, (F.silu(gate) * value).unsqueeze(-1)).squeeze(-1)

    @torch.inference_mode()
    def invoke(self):
        context = self.kernel.checks._CAPTURING
        token = context.set(torch.cuda.is_current_stream_capturing())
        try:
            if self.token_policy is not None:
                self._single_rows()
                return
            if self.group:
                project, packed = self.tables._panel(
                    self.binding, self.x, self.ids, self.up, self.down
                )
                z = project(packed, True)
            else:
                z = self.up.project(self.x, self.ids)
            mid = self.x.new_empty((self.n * 8, 512))
            self.moe._activate[(self.n * 32,)](
                z, self.silu, mid, None, VECTORS=self.group, num_warps=1
            )
            self.out = (
                project(mid, False) if self.group else self.down.project(mid, self.ids)
            )
        finally:
            context.reset(token)


def _signed_verifier_case(profile, width, stride, group):
    def setup(self):
        self._setup(profile, width, stride, group)

    route = "group" if group else "separate"
    key = f"{profile}_n{width}_s{stride}_{route}"
    setattr(Qwen4SignedVerifier, "setup_" + key, setup)
    setattr(Qwen4SignedVerifier, "benchmark_" + key, Qwen4SignedVerifier.invoke)
    setattr(Qwen4SignedVerifier, "verify_" + key, Qwen4SignedVerifier.reference)


for _table in ("sign31", "walsh84", "stripe84", "dual84"):
    for _n in (2, 8, 16):
        for _stride in (0, 4, 8):
            for _group in (False, True):
                _signed_verifier_case(_table, _n, _stride, _group)


def _single_verifier_case(profile, n, policy):
    def setup(self):
        self._setup(profile, n, 8, False, token_policy=policy)

    key = f"{profile}_n{n}_s8_{policy}"
    setattr(Qwen4SignedVerifier, "setup_" + key, setup)
    setattr(Qwen4SignedVerifier, "benchmark_" + key, Qwen4SignedVerifier.invoke)
    setattr(Qwen4SignedVerifier, "verify_" + key, Qwen4SignedVerifier.reference)


for _n in (1, 32):
    _single_verifier_case("dual84", _n, "token")
    for _policy in ("token", "digits", "mul"):
        _single_verifier_case("quint84", _n, _policy)


class Qwen4VocabPanel(Benchmark):
    """Exact GB10 vocabulary projection in two layouts, each with 128 positions.

    Input splitting, packing and the complete 248,320 outputs are timed.
    Prepare the weights and check every BF16 result against 128 independent
    PyTorch projections only during setup. No checkpoint required.
    """

    seed = 741
    cuda_graph = True
    bitwise_verification = True

    @torch.inference_mode()
    def _setup(self, profile, prepared):
        import hashlib

        if profile not in ("w4", "lossless") or type(prepared) is not bool:
            raise ValueError("Expected a full W4 or lossless vocabulary")
        self.prepared = prepared
        panel = importlib.import_module(self.kernel.__name__ + ".vocab_panel")
        dense = importlib.import_module(self.kernel.__name__ + ".dense")
        packing = importlib.import_module(self.kernel.__name__ + ".packing")
        self.pairs = panel.pairs
        rng = torch.Generator(device=self.device).manual_seed(self.seed)
        self.x = torch.randn(
            128, 1, 2048, dtype=torch.bfloat16, device=self.device, generator=rng
        )
        self.x[0].zero_()
        self.x[31::32].fill_(-0.0)
        self.x[45] *= 2.0**-123
        self.x[96] *= 2.0**62
        self.binding = panel.front.qualify(self.x.device)
        shape = (97, 2560, 2048)
        if profile == "lossless":
            raw = torch.randn(
                *shape, dtype=torch.bfloat16, device=self.device, generator=rng
            )
            raw[:, ::173, ::128] = 2**22
            raw[:, ::173, 1::128] = -(2**-27)
            w = self.kernel.lossless.encode(raw)
            if not w.literals.numel():
                raise RuntimeError("Missing literal rows")
        else:
            w = packing.Packed(shape, 4, 32, self.x.device)
            w.low.random_(-(2**31), 2**31, generator=rng)
            w.scale.uniform_(0.025, 0.24, generator=rng)
            w.bias.uniform_(-1.75, -0.25, generator=rng)
            w.column.uniform_(0.75, 1.25, generator=rng)
            raw = w.reference()

        def digest(*values):
            h = hashlib.sha256()
            for val in values:
                for chunk in val.view(-1).split(1 << 23):
                    h.update(chunk.view(torch.uint8).cpu().numpy())
            return h.hexdigest()

        self.kernel.lanes.transform(w)
        self.op = dense.PackedLinear(w)
        self.cache = panel._Prepared(self.binding, self.op, self.x.device)
        want = torch.cat([F.linear(row, raw.view(-1, 2048)) for row in self.x.split(1)])
        if want.shape != (128, 1, 248320) or not torch.isfinite(want).all():
            raise RuntimeError("Invalid full vocabulary")
        self.params = {
            "profile": profile,
            "prepared": prepared,
            "positions": 128,
            "input_width": 2048,
            "output_width": 248320,
            "prepared_bytes": self.cache.nbytes,
            "inputs_sha256": digest(self.x, raw),
            "reference_sha256": digest(want),
        }
        self.invoke()
        Qwen4LinkedBF16.compare(self.out, want)
        Qwen4LinkedBF16.compare(self.out, self.reference())

    def _project(self, prepared):
        chunks = self.x.split(16)
        if prepared:
            return self.cache.project(self.binding, self.op, torch.cat(chunks))
        return self.pairs.vocabulary(self.binding, self.op, chunks, interleaved=True)

    @torch.inference_mode()
    def invoke(self):
        self.out = self._project(self.prepared)

    @torch.inference_mode()
    def reference(self):
        return self._project(not self.prepared)


def _vocab_panel_case(profile, prepared):
    def setup(self):
        self._setup(profile, prepared)

    key = profile + ("_prepared" if prepared else "_packed")
    setattr(Qwen4VocabPanel, "setup_" + key, setup)
    setattr(Qwen4VocabPanel, "benchmark_" + key, Qwen4VocabPanel.invoke)
    setattr(Qwen4VocabPanel, "verify_" + key, Qwen4VocabPanel.reference)


for _vocab in ("w4", "lossless"):
    for _keep_head in (False, True):
        _vocab_panel_case(_vocab, _keep_head)


class Qwen4RowTiles(_ExpertPrefill, Benchmark):
    """One full expert layer after sorting and job construction.

    Compare 64, 96 and 128 token rows per long job. Use the same measured
    BF16 routing counts for both weight formats. Weights, order within each
    token and activations are synthetic. Check the independent dense expert
    results outside graph capture and timing, including after input edits.
    Time against the fixed 64-row device plan. The 64 vs 64 pair measures
    timing noise. The dense grouped_mm needs host copies on this stack.
    """

    cuda_graph = True
    bitwise_verification = True
    seed = 741
    counts: ClassVar[dict[int, str]] = {
        8154: _ExpertPrefill.counts[8154],
        16676: _ExpertPrefill.counts[16676],
        32257: (
            "36016800030002002503b607ec00670218004f03926058003b1ba4004c005a03b8009c0f7d30"
            "040012000000c3005e00000039126800e8010000170000004807ae000500a120bf0002000000"
            "0000030008000300000048000e00aa195c092b081600e7002801010013029a00000039000500"
            "0500a8002200805300000000f400140022008f00720002002300dd0201005b0000001a04450f"
            "a204e20000002437700ef50000000f008f022300c7001b00010017003600c80201000100fb02"
            "ef000d0002002e006700b2002000ac010f0003003d001d0073020100270019000a0009005402"
            "00000f00c206c80063000300110000002a00000000001301610016000000d2000f0158000100"
            "00017d01ee070400d200140023009008090002007d001901130a0000f80fac0000000800f200"
            "800158002e004900aa00120111031a008b000c00c6380100000009003300610472009c020000"
            "02006f00f3026100f403bf232708ac0200000000000019017b002d0000007c1a09077e00150c"
            "7700f002d50950070d000c0053000300080085130000e6259a0000006e09b802170000000100"
            "43000000ce003d007b004e004726880d9900fa01f700ee00780d020037007700a002b400d200"
            "0200b3023901ed0211007000000101000100300105000f0006002d03722f00000d0115030e00"
            "090052001801ec00000003008301cb065000"
        ),
    }

    @torch.inference_mode()
    def prepare(self, n, mode, width):
        import hashlib

        if not (
            type(n) is int
            and n in self.counts
            and mode in ("bf16", "w3")
            and type(width) is int
            and width in (64, 96, 128)
        ):
            raise ValueError("Use a measured length and a supported row width")
        counts = self.histogram(n)
        self.mode = mode
        dev = torch.empty(0, device=self.device).device
        api = self.kernel
        front = api.front
        self.stage = importlib.import_module(api.__name__ + ".exponent_stage")
        cyclic = self.cyclic = importlib.import_module(api.__name__ + ".w3")
        self.binding = self.stage.exponent.qualify(dev)
        rng = torch.Generator(device=dev).manual_seed(self.seed + n)
        routing = torch.tensor(
            [j for j, c in enumerate(counts) for _ in range(c)], device=dev
        )
        self.ids = (
            routing.view(8, n)
            .T[torch.randperm(n, device=dev, generator=rng)]
            .contiguous()
        )
        k = api.kernels
        self.index, self.plan = (
            k._extended_schedule(self.ids)
            if n > 8192
            else k.schedule(self.ids, checked=True)
        )
        self.baseline = self.plan
        if width != 64:
            index, plan = k._extended_schedule(
                self.ids, tiles=k._RowTiles(width, width)
            )
            if not torch.equal(index, self.index) or not torch.equal(
                plan[0], self.plan[0]
            ):
                raise RuntimeError("Changed sorted rows")
            self.plan = plan

        def sample(*shape):
            return torch.randn(shape, dtype=torch.bfloat16, device=dev, generator=rng)

        self.x = sample(n, 2048)
        self.x[0].zero_()
        self.x[1] *= 2.0**-126
        self.x[::19, ::32] = -0.0
        self.gates = sample(n, 8).softmax(-1)
        self.act = torch.nn.SiLU().eval()
        self.table = self.act(
            torch.arange(65536, device=dev).short().view(torch.bfloat16)
        )
        digest = hashlib.sha256()

        def stamp(t):
            digest.update(t.contiguous().view(torch.uint8).cpu().numpy())

        for t in (self.x, self.ids, self.gates, self.index):
            stamp(t)

        def build(m, k):
            if mode == "bf16":
                bank = sample(8, m, k) / 32
                bank[::2, 0].zero_()
                bank[1::2, 3, ::32] *= 2.0**10
                gain = (
                    1 + torch.arange(32, device=dev, dtype=torch.bfloat16) / 64
                ).view(32, 1, 1, 1)
                stamp(bank)
                stamp(gain)
                dense = (bank * gain).view(256, m, k)
                return self.stage.exponent.Exponents(dense, self.binding), dense
            w = api.trellis.Expert((256, m, k), 3, 128, dev, cyclic=True)
            for codes in (w.low, w.high):
                codes.random_(-32768, 32768, generator=rng)
            w.column.uniform_(0.25, 1.75, generator=rng)
            w.scale.uniform_(-0.125, 0.125, generator=rng)
            for t in (w.low, w.high, w.scale, w.column, w.bias):
                stamp(t)
            # Restore from the original layout before transposing W3 storage.
            dense = w.reference()
            return cyclic.transform(w), dense

        self.up, self.raw_up = build(1024, 2048)
        self.down, self.raw_down = build(2048, 512)
        self.cols = cyclic.ColumnPlan([self.up, self.down]) if mode == "w3" else None
        with front.observe() as hits:
            self.invoke()
        mode_key = "exp" if mode == "bf16" else "w3"
        tile = "fused_long" if width == 64 else f"rows{width}"
        if any(hits.count(f"{mode_key}_{tile}_{side}") != 1 for side in ("up", "down")):
            raise RuntimeError(f"Missing wide expert projections {hits}")
        gold = self.dense()
        if not torch.isfinite(gold).all():
            raise RuntimeError("Invalid expert result")
        Qwen4LinkedBF16.compare(self.out, gold)
        Qwen4LinkedBF16.compare(self.reference(), gold)
        self.params = {
            "tokens": n,
            "rows": n * 8,
            "layer": 17,
            "experts": sum(c > 0 for c in counts),
            "width": width,
            "weights": mode,
            "input_sha256": digest.hexdigest(),
            "reference_sha256": hashlib.sha256(
                gold.contiguous().view(torch.uint8).cpu().numpy()
            ).hexdigest(),
            "output_elements": n * 2048,
            "jobs": self.plan[2][4:6],
        }

    @torch.inference_mode()
    def invoke(self):
        self.out = self._project(self.plan)

    @torch.inference_mode()
    def reference(self):
        return self._project(self.baseline)

    def _project(self, plan):
        f = self.kernel.front
        if self.mode == "bf16":
            inv = self.stage._inverse(self.binding, self.index)
            args = (self.index, plan, self.table)
            y = self.stage._project(self.binding, self.x, self.up, *args)
            z = self.stage._project(self.binding, y, self.down, *args)
        else:
            mark = self.cyclic.checks._CAPTURING.set(True)
            try:
                with (
                    f.active(self.binding, self.ids[:, 0][None]),
                    f._staged_prefill(self.cols, gate=self.table),
                ):
                    y, inv = f._gate_up(
                        self.binding,
                        self.x,
                        self.index,
                        plan,
                        self.up,
                        self.table,
                        self.act,
                    )
                    z = self.kernel.kernels.grouped(y, self.down, plan)
            finally:
                self.cyclic.checks._CAPTURING.reset(mark)
        return f._reduce(self.binding, z, self.gates, inv)

    @torch.inference_mode()
    def dense(self):
        f = self.kernel.front
        x, inv = f._fanout(self.binding, self.x, self.index)
        a, b = F.grouped_mm(x, self.raw_up.transpose(1, 2), offs=self.plan[0]).chunk(
            2, -1
        )
        y = F.silu(a) * b
        del x, a, b
        z = F.grouped_mm(y, self.raw_down.transpose(1, 2), offs=self.plan[0])
        return f._reduce(self.binding, z, self.gates, inv)


def _row_tiles(n, mode, width):
    def setup(self):
        self.prepare(n, mode, width)

    key = f"{mode}_p{n}_r{width}"
    cls = Qwen4RowTiles
    setattr(cls, "setup_" + key, setup)
    setattr(cls, "benchmark_" + key, cls.invoke)
    setattr(cls, "verify_" + key, cls.reference)


for _tokens in Qwen4RowTiles.counts:
    for _policy in ("bf16", "w3"):
        for _tile in (64, 96, 128):
            _row_tiles(_tokens, _policy, _tile)


class Qwen4W3Gate(Benchmark):
    """Cyclic W3 route gathering, projection, BF16 SiLU and output permutation.

    Synthetic IDs bracket decoder reuse with all eight experts shared or
    no overlap. Compare each BF16 word with independent eager products.
    Dense restoration, hashing and checking stay outside the timed path.
    """

    cuda_graph = True
    bitwise_verification = True
    seed = 741

    @torch.inference_mode()
    def prepare(self, n, pattern, mode, warps):
        import hashlib

        api = self.kernel
        dev = torch.empty(0, device=self.device).device
        self.binding = api.front.qualify(dev)
        self.w3 = importlib.import_module(api.__name__ + ".w3")
        self.moe = importlib.import_module(api.__name__ + ".moe")
        self.n = n
        self.policy = None if mode == "split" else (mode, warps)
        rng = torch.Generator(device=dev).manual_seed(self.seed + n)
        self.x = torch.randn((n, 2048), device=dev, dtype=torch.bfloat16, generator=rng)
        self.x[::2, ::8] = -0.0
        self.x[1::2, 1::16] *= 2.0**-126
        order = torch.randperm(256, device=dev, generator=rng)
        self.ids = (
            order[:8].repeat(n, 1)
            if pattern == "common"
            else order[: n * 8].view(n, 8).clone()
        )
        w = api.trellis.Expert((256, 1024, 2048), 3, 128, dev, cyclic=True)
        for codes in (w.low, w.high):
            codes.random_(-32768, 32768, generator=rng)
        w.column.uniform_(0.25, 1.75, generator=rng)
        w.scale.uniform_(-0.125, 0.125, generator=rng)
        self.silu = F.silu(torch.arange(65536, device=dev).short().view(torch.bfloat16))
        digest = hashlib.sha256()
        for t in (
            self.x,
            self.ids,
            w.low,
            w.high,
            w.scale,
            w.column,
            w.bias,
            self.silu,
        ):
            digest.update(t.contiguous().view(torch.uint8).cpu().numpy())
        self.raw = w.reference()
        self.up = self.w3.transform(w)
        self.cols = self.w3.ColumnPlan([self.up])
        with api.front.observe() as hits:
            self.invoke()
        layout = "narrow" if n <= 8 else "vectors"
        suffix = "up" if mode == "split" else "gate_" + mode
        expected = ["gather_vectors", f"w3_{layout}_{suffix}"]
        if hits != expected:
            raise RuntimeError(f"Changed W3 verifier path {hits}")
        gold = self.reference()
        if not torch.isfinite(gold).all():
            raise RuntimeError("Invalid gate reference")
        Qwen4LinkedBF16.compare(self.out, gold)
        self.params = {
            "tokens": n,
            "experts": 8 if pattern == "common" else n * 8,
            "pattern": pattern,
            "mode": mode,
            "warps": warps,
            "layout": layout,
            "output_elements": n * 8 * 512,
            "input_sha256": digest.hexdigest(),
            "reference_sha256": hashlib.sha256(
                gold.view(torch.uint8).cpu().numpy()
            ).hexdigest(),
        }

    @torch.inference_mode()
    def invoke(self):
        f = self.kernel.front
        mark = self.w3.checks._CAPTURING.set(True)
        try:
            with f._column_tiles(self.cols), f.narrow_experts(self.n <= 8):
                jobs, x = f._gather(self.binding, self.ids, activation=self.x)
                if self.policy is None:
                    z = self.w3.project(x, self.up, self.ids, jobs, vectors=True)
                    self.out = self.x.new_empty((self.n * 8, 512))
                    self.moe._activate[(self.n * 32,)](
                        z, self.silu, self.out, VECTORS=True, num_warps=1
                    )
                else:
                    self.out = self.w3._gated(
                        x, self.up, self.ids, jobs, self.silu, self.policy
                    )
        finally:
            self.w3.checks._CAPTURING.reset(mark)

    @torch.inference_mode()
    def reference(self):
        # Do not rely on the route map, cyclic decode or the fused lookup.
        rows = self.x.repeat_interleave(8, 0)
        projection = torch.cat(
            [
                torch.bmm(self.raw[key], r.unsqueeze(-1)).squeeze(-1)
                for key, r in zip(self.ids, rows.split(8), strict=True)
            ]
        )
        gate, value = projection.chunk(2, -1)
        y = F.silu(gate) * value
        return y.view(-1, 4, 4, 2).transpose(1, 2).contiguous().view(-1, 512)


def _w3_gate(n, pattern, mode, warps):
    def setup(self):
        self.prepare(n, pattern, mode, warps)

    suffix = mode if mode == "split" else mode + str(warps)
    key = f"{pattern}_n{n}_{suffix}"
    cls = Qwen4W3Gate
    setattr(cls, "setup_" + key, setup)
    setattr(cls, "benchmark_" + key, cls.invoke)
    setattr(cls, "verify_" + key, cls.reference)


for _n in (2, 4, 8, 16):
    for _pattern in ("common", "spread"):
        _w3_gate(_n, _pattern, "split", 4)
        for _gate in ("serial", "shared", "twin"):
            for _w in (2, 4, 8):
                _w3_gate(_n, _pattern, _gate, _w)


class Qwen4PromptHeads(Benchmark):
    """Joint 256 + 4 projections on real prefill dimensions.

    Deliver both outputs directly into disjoint slices of one flat tensor.
    Include the panel transpose on every replay only in the repack case.
    """

    seed = 6117
    cuda_graph = True
    bitwise_verification = True

    @torch.inference_mode()
    def prepare(self, n, mode):
        import hashlib

        self.n = n
        self.mode = mode
        dev = torch.empty(0, device=self.device).device
        self.mod = importlib.import_module(self.kernel.__name__ + ".prompt_heads")
        self.binding = self.kernel.front.qualify(dev)
        rng = torch.Generator(device=dev).manual_seed(self.seed + n)

        def sample(*dims):
            return torch.randn(dims, dtype=torch.bfloat16, device=dev, generator=rng)

        self.x = sample(1, n, 8192)
        self.x[:, 0].fill_(-0.0)
        self.x[:, 1].mul_(2.0**-127)
        self.x[:, 2].mul_(2.0**90)
        self.x[:, 3, ::2].mul_(128)
        self.w = sample(256, 8192) * 0.017
        self.g = sample(4, 8192) * 0.005
        self.table = F.silu(
            torch.arange(65536, device=dev).short().view(torch.bfloat16)
        )
        self.height = 32 if mode == "rows32" else 64
        self.symbol = (
            "prompt_heads"
            if mode == "rows32"
            else (
                "prompt_heads_rows64" if mode == "rows64" else "prompt_heads_panels64"
            )
        )
        self.matrix = self.mod._pack(self.w) if mode == "panels64" else self.w
        self.out = self.x.new_empty(n * 260)
        h = hashlib.sha256()
        for t in (self.x, self.w, self.g, self.table):
            h.update(t.view(torch.uint8).cpu().numpy())
        self.invoke()
        gold = self.reference()
        Qwen4LinkedBF16.compare(self.out, gold)
        if not torch.isfinite(gold).all():
            raise RuntimeError("Nonfinite prompt heads")
        self.params = {
            "tokens": n,
            "mode": mode,
            "symbol": self.symbol,
            "output_elements": 260 * n,
            "input_sha256": h.hexdigest(),
            "reference_sha256": hashlib.sha256(
                gold.view(torch.uint8).cpu().numpy()
            ).hexdigest(),
            "panel_bytes": self.w.nbytes if mode == "panels64" else 0,
        }

    @torch.inference_mode()
    def invoke(self):
        _, f, launch = self.binding
        w = self.mod._pack(self.matrix) if self.mode == "repack" else self.matrix
        launch(
            f[self.symbol],
            2,
            4 * self.height,
            self.x,
            w,
            self.g,
            self.table,
            self.out[: self.n * 256],
            self.out[self.n * 256 :],
            rows=(self.n + self.height - 1) // self.height,
            control=self.n,
        )

    @torch.inference_mode()
    def reference(self):
        inner = F.silu(F.linear(self.x, self.w) / 4)
        g = F.linear(self.x, self.g)
        return torch.cat((inner.flatten(), g.flatten()))


def _head_layout(n, mode):
    def setup(self):
        self.prepare(n, mode)

    key = f"p{n}_{mode}"
    cls = Qwen4PromptHeads
    setattr(cls, "setup_" + key, setup)
    setattr(cls, "benchmark_" + key, cls.invoke)
    setattr(cls, "verify_" + key, cls.reference)


for _tokens in (6145, 8192, 8195, 16676, 32257, 32768):
    for _method in ("rows32", "rows64", "panels64", "repack"):
        _head_layout(_tokens, _method)


class Qwen4DeltaGate(Benchmark):
    """Native, narrow pair or direct rates, with the same byte packing.

    The two outputs have distinct dtypes. Preserve every bit and verify
    both using a single tensor on standard benchmark runners. Every input
    and lookup value is synthetic. No checkpoint or prompt is required.
    """

    cuda_graph = True
    bitwise_verification = True
    seed = 741
    sizes: ClassVar[dict[str, list[int]]] = {
        "start": [33, 34, 47, 48],
        "switch": [49, 50, 51, 52, 61, 62, 63, 64],
        "middle": [65, 66, 80, 81, 96, 97, 113, 114],
        "tail": [115, 116, 117, 118, 119, 120, 115, 120],
        "end": [121, 122, 123, 124, 125, 126, 127, 128],
        "mixed4": [33, 61, 115, 128],
        "mixed8": [33, 48, 49, 64, 65, 114, 115, 121],
        "mixed16": [
            33,
            40,
            48,
            49,
            61,
            64,
            65,
            80,
            96,
            113,
            114,
            115,
            116,
            120,
            121,
            128,
        ],
        "full": [
            128,
            128,
            128,
            128,
            128,
            128,
            128,
            128,
            128,
            128,
            128,
            128,
            128,
            128,
            128,
            128,
        ],
    }
    modes = ("native", "gate", "rates", "decay")

    @torch.inference_mode()
    def prepare(self, shape, mode):
        import hashlib

        if shape not in self.sizes or mode not in self.modes:
            raise ValueError("Use a registered DeltaNet gate profile")
        self.lengths = tuple(self.sizes[shape])
        self.mode = mode
        dev = torch.empty(0, device=self.device).device
        self.pg = importlib.import_module(self.kernel.__name__ + ".prompt_gate")
        self.binding = self.pg.qualify(dev)
        self.plan = self.pg.Plan(self.lengths, dev)
        n = self.plan.tokens
        rng = torch.Generator(device=dev).manual_seed(self.seed + n)

        def sample(*size):
            return torch.randn(size, generator=rng, device=dev, dtype=torch.bfloat16)

        self.x = sample(1, n, 2048)
        self.a = sample(32, 2048) / 64
        self.b = sample(32, 2048) / 64
        self.log = sample(32)
        self.bias = sample(32).abs().clamp_(min=2.0**-6, max=16)
        self.bias[::2] *= -1
        self.x[:, ::31] *= 1024
        self.x[:, 1::31].zero_()
        self.x[:, 2::31] *= 2.0**-120
        self.table = (
            self.pg.Rates(self.log, self.bias, compact=mode == "decay")
            if mode in ("rates", "decay")
            else None
        )
        digest = hashlib.sha256()
        for t in (self.x, self.a, self.b, self.log, self.bias):
            digest.update(t.view(torch.uint8).cpu().numpy())
        gold = self.reference()
        with self.kernel.front.observe() as hits:
            self.invoke()
        if mode != "native" and hits.count("prompt_" + mode) != 1:
            raise RuntimeError("Missing DeltaNet gate call")
        if not torch.equal(self.out, gold):
            raise RuntimeError("DeltaNet coefficients differ")
        self.params = {
            "lengths": list(self.lengths),
            "tokens": n,
            "mode": mode,
            "output_bytes": gold.numel(),
            "lookup_bytes": self.table.decay.nbytes + self.table.scale.nbytes
            if self.table
            else 0,
            "work_items": self.plan.rows,
            "input_sha256": digest.hexdigest(),
            "reference_sha256": hashlib.sha256(gold.cpu().numpy()).hexdigest(),
        }

    @staticmethod
    def _pack(g, beta):
        return torch.cat((g.view(torch.uint8), beta.view(torch.uint8)), dim=-1)

    def _finish(self, a, b):
        return self._pack(
            -self.log.float().exp() * F.softplus(a.float() + self.bias), b.sigmoid()
        )

    @torch.inference_mode()
    def invoke(self):
        if self.mode == "native":
            self.out = self.reference()
            return
        mark = self.pg.checks._CAPTURING.set(True)
        try:
            y, z = self.plan.apply(self.binding, self.x, self.a, self.b, self.table)
        finally:
            self.pg.checks._CAPTURING.reset(mark)
        self.out = self._finish(y, z) if self.mode == "gate" else self._pack(y, z)

    @torch.inference_mode()
    def reference(self):
        parts = self.x.split(self.lengths, dim=1)
        a = torch.cat([F.linear(t, self.a) for t in parts], dim=1)
        b = torch.cat([F.linear(t, self.b) for t in parts], dim=1)
        return self._finish(a, b)


def _delta_pair(shape, mode):
    def setup(self):
        self.prepare(shape, mode)

    key = f"{shape}_{mode}"
    cls = Qwen4DeltaGate
    setattr(cls, "setup_" + key, setup)
    setattr(cls, "benchmark_" + key, cls.invoke)
    setattr(cls, "verify_" + key, cls.reference)


for _profile in Qwen4DeltaGate.sizes:
    for _gate_mode in Qwen4DeltaGate.modes:
        _delta_pair(_profile, _gate_mode)
