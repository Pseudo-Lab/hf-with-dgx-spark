"""GB10 attention, causal group selection and DeltaNet recurrence."""

import hashlib
import importlib
import os
import weakref
from typing import ClassVar

import torch
from kernels.benchmark import Benchmark


def _digest(*values):
    h = hashlib.sha256()
    for x in values:
        h.update(x.contiguous().view(torch.uint8).cpu().numpy())
    return h.hexdigest()


class _DeltaInput:
    """A shared stimulus and two independent checks for one DeltaNet layer."""

    seed = 355
    bitwise_verification = True
    cuda_graph = True

    @staticmethod
    def same(actual, expected, dtype):
        if (
            actual.dtype != dtype
            or expected.dtype != dtype
            or actual.shape != expected.shape
            or not torch.equal(
                actual.view(torch.int16 if dtype == torch.bfloat16 else torch.int32),
                expected.view(torch.int16 if dtype == torch.bfloat16 else torch.int32),
            )
        ):
            raise RuntimeError(f"DeltaNet {dtype} bit mismatch")

    @torch.inference_mode()
    def inputs(self, tokens, *, head_first=False, fingerprint=False):
        self.head_first = head_first

        def rand(*shape):
            return torch.randn(1, 32, *shape, device=self.device, dtype=torch.float32)

        c = (tokens + 63) // 64
        self.args = (
            rand(c, 64, 128) * 0.016,
            rand(c, 64, 128) * 0.016,
            rand(c, 128, 64).transpose(-1, -2) * 0.016,
            rand(c, 128, 64).transpose(-1, -2) * 0.25,
            rand(c, 64, 64) * 0.016,
            rand(c).sigmoid(),
            rand(128, 128),
            tokens,
        )
        if not self.kernel.chunk_scan.eligible(*self.args):
            raise RuntimeError("Unsupported DeltaNet scan layout or precision")
        self.launch()
        direct = self.kernel.integration.prefill._loop(*self.args)
        self.same(self.out, direct[0], torch.bfloat16)
        self.same(self.final, direct[1], torch.float32)
        baseline, state = self.kernel.chunk_scan.scan(*self.args)
        self.same(self.out, baseline, torch.bfloat16)
        self.same(self.final, state, torch.float32)
        if fingerprint:
            self.params = {
                "tokens": tokens,
                "symbol": "delta_scan_heads" if head_first else "delta_scan",
                "inputs_sha256": _digest(*self.args[:-1]),
                "reference_sha256": _digest(direct[0]),
                "state_sha256": _digest(direct[1]),
            }

    @torch.inference_mode()
    def launch(self):
        with self.kernel.rust_scan(head_first=self.head_first) as calls:
            self.out, self.final = self.kernel.chunk_scan.dispatch(*self.args)
        if calls != {("delta_scan_heads" if self.head_first else "delta_scan"): 1}:
            raise RuntimeError("Expected one CUDA Rust DeltaNet scan")

    @torch.inference_mode()
    def reference(self):
        # Independent of the captured benchmark. The CLI may time this
        # reference before the first replay writes the graph outputs.
        return self.kernel.chunk_scan.scan(*self.args)[0]


class Qwen4DeltaScan(_DeltaInput, Benchmark):
    """One prefill recurrence with a partial chunk and two full-chunk workloads."""

    def setup_partial(self):
        self.inputs(1025)

    def setup_short(self):
        self.inputs(256)

    def setup_long(self):
        self.inputs(8192)

    benchmark_short = benchmark_long = benchmark_partial = _DeltaInput.launch
    verify_short = verify_long = verify_partial = _DeltaInput.reference


class Qwen4DeltaHeadOrder(_DeltaInput, Benchmark):
    """Pair the two CTA schedules for a 32-head DeltaNet recurrence.

    Both paths materialize the BF16 sequence and FP32 final state.
    The single-tensor CLI compares the sequence. Setup checks both and
    stores fingerprints without synchronizing inside the timed calls.
    """

    def setup_p256_slice(self):
        self.inputs(256, head_first=False, fingerprint=True)

    def setup_p256_heads(self):
        self.inputs(256, head_first=True, fingerprint=True)

    def setup_p1025_slice(self):
        self.inputs(1025, head_first=False, fingerprint=True)

    def setup_p1025_heads(self):
        self.inputs(1025, head_first=True, fingerprint=True)

    def setup_p8154_slice(self):
        self.inputs(8154, head_first=False, fingerprint=True)

    def setup_p8154_heads(self):
        self.inputs(8154, head_first=True, fingerprint=True)

    def setup_p16676_slice(self):
        self.inputs(16676, head_first=False, fingerprint=True)

    def setup_p16676_heads(self):
        self.inputs(16676, head_first=True, fingerprint=True)

    def setup_p32257_slice(self):
        self.inputs(32257, head_first=False, fingerprint=True)

    def setup_p32257_heads(self):
        self.inputs(32257, head_first=True, fingerprint=True)

    benchmark_p256_slice = _DeltaInput.launch
    verify_p256_slice = _DeltaInput.reference
    benchmark_p256_heads = _DeltaInput.launch
    verify_p256_heads = _DeltaInput.reference
    benchmark_p1025_slice = _DeltaInput.launch
    verify_p1025_slice = _DeltaInput.reference
    benchmark_p1025_heads = _DeltaInput.launch
    verify_p1025_heads = _DeltaInput.reference
    benchmark_p8154_slice = _DeltaInput.launch
    verify_p8154_slice = _DeltaInput.reference
    benchmark_p8154_heads = _DeltaInput.launch
    verify_p8154_heads = _DeltaInput.reference
    benchmark_p16676_slice = _DeltaInput.launch
    verify_p16676_slice = _DeltaInput.reference
    benchmark_p16676_heads = _DeltaInput.launch
    verify_p16676_heads = _DeltaInput.reference
    benchmark_p32257_slice = _DeltaInput.launch
    verify_p32257_slice = _DeltaInput.reference
    benchmark_p32257_heads = _DeltaInput.launch
    verify_p32257_heads = _DeltaInput.reference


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


class Qwen4RankedAttention(Benchmark):
    """Select four-token groups, then score 16 successive positions on GB10."""

    bitwise_verification = True
    cuda_graph = True
    seed = 284601

    @torch.inference_mode()
    def inputs(self, cap, start, split, rust=False, *, striped=False):
        rng = torch.Generator(device=self.device).manual_seed(self.seed + cap)
        self.rust = rust
        self.striped = striped

        def bf(*shape):
            return torch.randn(
                *shape, device=self.device, dtype=torch.bfloat16, generator=rng
            )

        self.start = start
        self.split = split
        self.positions = torch.arange(start, start + 16, device=self.device)
        self.q = bf(16, 1, 16, 256)
        self.iq = bf(16, 1, 4, 128)
        self.k = bf(1, 2, cap, 256)
        # Keep independent raw keys for SDPA. The measured graph starts
        # from a resident prefix and excludes the one-time layout change.
        self.physical = self.k
        if striped:
            self.physical = torch.empty_like(self.k)
            self.kernel.watch._write(self.physical, self.k)
        self.v = bf(1, 2, cap, 256)
        self.groups = bf(1, cap // 4, 128)
        self.groups[:, 32:64].copy_(self.groups[:, :32])
        self.iq[::5].zero_()
        self.unsafe = self.positions.new_empty(cap, dtype=torch.bool)
        self.kernel.watch.mark(self.k, self.v, self.unsafe, None, cap)
        # Check membership separately. A wrong decision need not change
        # the final BF16 output if its probability rounds to zero.
        with self.kernel.ranking.observe(prior=not rust) as trace:
            mask = self.kernel.causal.selection(self.iq, self.groups, self.positions)
        if trace != ([(cap // 4, 16)] if rust else []):
            raise RuntimeError("Unexpected ranked index kernel")
        if not torch.equal(mask, self.reference_mask()):
            raise RuntimeError("Top-512 membership differs")
        stripes = []
        with self.kernel.suffix.observe(stripes=stripes) as calls:
            self.benchmark_joint4()
        if stripes != (calls if striped else []):
            raise RuntimeError("Unexpected sparse K layout")
        if calls != ([(cap, 8)] * 2 if split else [(cap, 16)]):
            raise RuntimeError("Expected the GB10 sparse attention kernel")
        if not torch.equal(
            self.out.view(torch.int16), self.verify_joint4().view(torch.int16)
        ):
            raise RuntimeError("Ranked BF16 attention mismatch")

    def setup_joint4(self):
        self.inputs(4096, 2045, False)

    def setup_joint8(self):
        self.inputs(8192, 4093, False)

    def setup_joint16(self):
        self.inputs(16384, 8195, False)

    def setup_joint32(self):
        self.inputs(32768, 32257, False)

    def setup_split4(self):
        self.inputs(4096, 2045, True)

    def setup_split8(self):
        self.inputs(8192, 4093, True)

    def setup_split16(self):
        self.inputs(16384, 8195, True)

    def setup_split32(self):
        self.inputs(32768, 32257, True)

    def setup_rust4(self):
        self.inputs(4096, 2045, False, True)

    def setup_rust8(self):
        self.inputs(8192, 4093, False, True)

    def setup_rust16(self):
        self.inputs(16384, 8195, False, True)

    def setup_rust32(self):
        self.inputs(32768, 32257, False, True)

    def setup_striped4(self):
        self.inputs(4096, 2045, False, True, striped=True)

    def setup_striped8(self):
        self.inputs(8192, 4093, False, True, striped=True)

    def setup_striped16(self):
        self.inputs(16384, 8195, False, True, striped=True)

    def setup_striped32(self):
        self.inputs(32768, 32257, False, True, striped=True)

    def selected(self, sl):
        causal = self.kernel.causal
        mask = causal.selection(self.iq[sl], self.groups, self.positions[sl])
        return causal.attend(
            self.q[sl],
            self.physical,
            self.v,
            self.positions[sl],
            mask,
            unsafe=self.unsafe,
            striped=self.striped,
        )

    @torch.inference_mode()
    def benchmark_joint4(self):
        with self.kernel.ranking.observe(prior=not self.rust):
            self.out = (
                torch.cat((self.selected(slice(0, 8)), self.selected(slice(8, 16))))
                if self.split
                else self.selected(slice(None))
            )

    def reference_mask(self):
        # Use one four-head GEMM per query. Merging all 64 rows can
        # change the FP32 reduction order and the last admitted group.
        width = self.groups.shape[1]
        keys = self.groups[0].float().T
        dots = torch.stack([q.view(4, 128).float() @ keys for q in self.iq])
        scores = dots.relu().sum(1) / 128**0.5
        columns = torch.arange(width, device=self.device)
        complete = (self.positions[:, None] + 1) // 4
        prior = columns < complete
        ids = scores.masked_fill(~prior, -torch.inf).topk(512).indices
        keep = torch.zeros_like(prior).scatter_(1, ids, True)
        return ((keep & prior) | (columns == complete)).repeat_interleave(4, dim=1)

    @torch.inference_mode()
    def verify_joint4(self):
        mask = self.reference_mask()
        rows = []
        for i in range(16):
            n = self.start + i + 1
            rows.append(
                torch.nn.functional.scaled_dot_product_attention(
                    self.q[i].view(1, 2, 8, 256),
                    self.k[:, :, :n].contiguous(),
                    self.v[:, :, :n].contiguous(),
                    mask[i, :n].view(1, 1, 1, n),
                    scale=0.0625,
                ).reshape(1, 1, 16, 256)
            )
        return torch.cat(rows)

    benchmark_joint8 = benchmark_joint16 = benchmark_joint32 = benchmark_joint4
    benchmark_split4 = benchmark_split8 = benchmark_split16 = benchmark_split32 = (
        benchmark_joint4
    )
    benchmark_rust4 = benchmark_rust8 = benchmark_rust16 = benchmark_rust32 = (
        benchmark_joint4
    )
    benchmark_striped4 = benchmark_striped8 = benchmark_striped16 = (
        benchmark_striped32
    ) = benchmark_joint4
    verify_striped4 = verify_striped8 = verify_striped16 = verify_striped32 = (
        verify_joint4
    )
    verify_rust4 = verify_rust8 = verify_rust16 = verify_rust32 = verify_joint4
    verify_joint8 = verify_joint16 = verify_joint32 = verify_joint4
    verify_split4 = verify_split8 = verify_split16 = verify_split32 = verify_joint4


def _stratified(n, device, gen):
    """Return QSA membership words, including the current partial group.

    Keep 64 nearby groups and one per stratum of the older history.
    Most offsets are shared by 16 queries. Redraw one in six per query.
    Group i represents keys 4*i..4*i+3. The consumer masks future keys.
    """

    def index(n):
        return torch.arange(n, device=device, dtype=torch.int32)

    valid = ((index(n) + 1) // 4)[:, None]
    bins = 512 - 64
    older = (valid - 64).clamp_min(bins)
    b = index(bins)[None, :]
    lo = b * older // bins
    hi = (b + 1) * older // bins

    def jitter(rows, cols):
        return torch.randint(
            0, 1 << 30, (rows, cols), device=device, generator=gen, dtype=torch.int32
        )

    offsets = jitter((n + 15) // 16, bins).repeat_interleave(16, dim=0)[:n]
    offsets[:, ::6] = jitter(n, (bins + 5) // 6)
    full = lo + offsets.remainder(hi - lo)
    active = torch.cat((full, older + index(65)[None, :]), dim=1)
    # Early rows see the entire prefix. A partial group at the exact
    # right edge may lie beyond the last allocated word. Do not write it.
    words = (n + 127) // 128
    use = (active <= valid) & (active < (n + 3) // 4)
    values = torch.where(use, 1 << (active % 32), 0)
    mask = torch.zeros(n, words, device=device, dtype=torch.int32)
    # Disjoint bit positions make the integer sum an exact OR.
    return mask.scatter_add_(1, (active // 32).clamp_max(words - 1).long(), values)


class _SparsePrefill:
    """Time packing and one QSA launch after eager device and layout checks."""

    seed = 391
    bitwise_verification = True
    cuda_graph = True

    digest = staticmethod(_digest)

    @staticmethod
    def compare(out, ref):
        if (
            out.dtype != torch.bfloat16
            or ref.dtype != out.dtype
            or out.shape != ref.shape
            or not torch.equal(out.view(torch.int16), ref.view(torch.int16))
        ):
            raise RuntimeError("Sparse prefill bit mismatch")

    @torch.inference_mode()
    def inputs(self, kind, n, symbol):
        gen = torch.Generator(device=self.device).manual_seed(self.seed)
        q, k, v = (
            torch.randn(
                1, n, h, 256, device=self.device, dtype=torch.bfloat16, generator=gen
            ).transpose(1, 2)
            for h in (16, 2, 2)
        )
        if kind == "stratified":
            mask = _stratified(n, self.device, gen)
        else:
            mask = torch.randint(
                -(2**31),
                2**31,
                (n, (n + 127) // 128),
                device=self.device,
                dtype=torch.int32,
                generator=gen,
            )
            mask[:, 0] |= 1
        if kind == "tiny":
            # The last tile needs both signs of zero. Catch the error even on
            # unmodified CLI versions, where equality has a tolerance.
            v[..., ::2] *= 2.0**-132
            v[..., 1::2] *= 2.0**-126
        elif kind == "blocks":
            # Empty interior tiles and empty 32-key panels. Keep a partial last tile.
            mask[:, 2:-1:4] = 0
            mask[:, 1:-1:2] &= 0x00FF00FF
        elif kind not in ("random", "stratified"):
            raise ValueError("Unknown sparse prefill workload")
        self.prompt = self.kernel.integration.prompt
        self.passage = importlib.import_module(".passage", self.kernel.__name__)
        self.args = (q, k, v, mask)
        self.selection = self.prompt.membership.Membership(mask)
        if not self.passage.eligible(q, k, v, self.selection):
            raise RuntimeError("Unsupported QSA layout or SDPA backend")
        base = self.prompt._get("attend", q)
        if base is None:
            raise RuntimeError("QSA CUDA Rust path unavailable")
        tiled = symbol in (
            "attend_pairs",
            "attend_pairs8",
            "attend_bands",
            "attend_bands8",
        )
        with self.kernel.pipelined_qsa(
            symbol != "attend",
            skip_empty=tiled or symbol in ("attend_sparse", "attend_grouped"),
            grouped=tiled or symbol == "attend_grouped",
            prompt_tiles=("values8" if symbol.endswith("8") else "auto")
            if tiled
            else None,
        ) as calls:
            self.fn = self.prompt._full(base, q)
        if calls != ({} if symbol == "attend" else {symbol: 1}):
            raise RuntimeError("Requested sparse kernel unavailable")
        self.invoke()
        ref = self.reference()
        self.compare(self.out, ref)
        self.params = {
            "tokens": n,
            "symbol": symbol,
            "inputs_sha256": self.digest(*self.args),
            "reference_sha256": self.digest(ref),
            "last_tile_negative_zeros": int(
                (ref[:, ((n - 1) // 128) * 128 :].view(torch.int16) == -32768).sum()
            ),
        }
        if kind == "tiny" and self.params["last_tile_negative_zeros"] == 0:
            raise RuntimeError("Missing signed-zero control")

    @torch.inference_mode()
    def invoke(self):
        self.out = self.prompt._attend(self.fn, *self.args)

    @torch.inference_mode()
    def reference(self):
        return self.passage.prefill(*self.args[:3], self.selection)


class Qwen4SparsePrefill(_SparsePrefill, Benchmark):
    """Original signed-zero, random and block masks."""

    def setup_tiny_plain(self):
        self.inputs("tiny", 2176, "attend")

    def setup_tiny_prefetch(self):
        self.inputs("tiny", 2176, "attend_prefetch")

    def setup_tiny_sparse(self):
        self.inputs("tiny", 2176, "attend_sparse")

    def setup_random_plain(self):
        self.inputs("random", 4096, "attend")

    def setup_random_prefetch(self):
        self.inputs("random", 4096, "attend_prefetch")

    def setup_random_sparse(self):
        self.inputs("random", 4096, "attend_sparse")

    def setup_blocks_plain(self):
        self.inputs("blocks", 8185, "attend")

    def setup_blocks_prefetch(self):
        self.inputs("blocks", 8185, "attend_prefetch")

    def setup_blocks_sparse(self):
        self.inputs("blocks", 8185, "attend_sparse")

    benchmark_tiny_plain = _SparsePrefill.invoke
    verify_tiny_plain = _SparsePrefill.reference
    benchmark_tiny_prefetch = _SparsePrefill.invoke
    verify_tiny_prefetch = _SparsePrefill.reference
    benchmark_tiny_sparse = _SparsePrefill.invoke
    verify_tiny_sparse = _SparsePrefill.reference
    benchmark_random_plain = _SparsePrefill.invoke
    verify_random_plain = _SparsePrefill.reference
    benchmark_random_prefetch = _SparsePrefill.invoke
    verify_random_prefetch = _SparsePrefill.reference
    benchmark_random_sparse = _SparsePrefill.invoke
    verify_random_sparse = _SparsePrefill.reference
    benchmark_blocks_plain = _SparsePrefill.invoke
    verify_blocks_plain = _SparsePrefill.reference
    benchmark_blocks_prefetch = _SparsePrefill.invoke
    verify_blocks_prefetch = _SparsePrefill.reference
    benchmark_blocks_sparse = _SparsePrefill.invoke
    verify_blocks_sparse = _SparsePrefill.reference


class Qwen4GroupedPrefill(_SparsePrefill, Benchmark):
    """One packed QSA layer, comparing the same mask across two CUDA Rust layouts.

    The long cases retain the top-k cardinality (512 completed groups + the
    partial group) with synthetic local and scattered selections. Timers include
    packing, not mask construction or the independent SDPA graph.
    """

    def setup_tiny_sparse(self):
        self.inputs("tiny", 2176, "attend_sparse")

    def setup_tiny_grouped(self):
        self.inputs("tiny", 2176, "attend_grouped")

    def setup_p8154_sparse(self):
        self.inputs("stratified", 8154, "attend_sparse")

    def setup_p8154_grouped(self):
        self.inputs("stratified", 8154, "attend_grouped")

    def setup_p16676_sparse(self):
        self.inputs("stratified", 16676, "attend_sparse")

    def setup_p16676_grouped(self):
        self.inputs("stratified", 16676, "attend_grouped")

    def setup_p32257_sparse(self):
        self.inputs("stratified", 32257, "attend_sparse")

    def setup_p32257_grouped(self):
        self.inputs("stratified", 32257, "attend_grouped")

    benchmark_tiny_sparse = _SparsePrefill.invoke
    verify_tiny_sparse = _SparsePrefill.reference
    benchmark_tiny_grouped = _SparsePrefill.invoke
    verify_tiny_grouped = _SparsePrefill.reference
    benchmark_p8154_sparse = _SparsePrefill.invoke
    verify_p8154_sparse = _SparsePrefill.reference
    benchmark_p8154_grouped = _SparsePrefill.invoke
    verify_p8154_grouped = _SparsePrefill.reference
    benchmark_p16676_sparse = _SparsePrefill.invoke
    verify_p16676_sparse = _SparsePrefill.reference
    benchmark_p16676_grouped = _SparsePrefill.invoke
    verify_p16676_grouped = _SparsePrefill.reference
    benchmark_p32257_sparse = _SparsePrefill.invoke
    verify_p32257_sparse = _SparsePrefill.reference
    benchmark_p32257_grouped = _SparsePrefill.invoke
    verify_p32257_grouped = _SparsePrefill.reference


class Qwen4ValuePanels(_SparsePrefill, Benchmark):
    """Repack V and run the selected CUDA Rust kernel on matched QSA masks.

    Compare the two dispatchers at the 30,720-row boundary. Include the
    signed-zero, random and block controls from Qwen4SparsePrefill.
    """


def _value_panel(case, tokens):
    kind = "stratified" if case.startswith("p") else case
    prefix = "pairs" if tokens >= 30720 else "bands"

    def install(suffix):
        key = case + "_" + suffix

        def setup(self):
            self.inputs(kind, tokens, "attend_" + suffix)

        setattr(Qwen4ValuePanels, "setup_" + key, setup)
        setattr(Qwen4ValuePanels, "benchmark_" + key, _SparsePrefill.invoke)
        setattr(Qwen4ValuePanels, "verify_" + key, _SparsePrefill.reference)

    install(prefix)
    install(prefix + "8")


for _label, _size in {
    "tiny": 2176,
    "random": 4096,
    "blocks": 8185,
    "p8154": 8154,
    "p16676": 16676,
    "p24576": 24576,
    "p30719": 30719,
    "p30720": 30720,
    "p32257": 32257,
    "p32768": 32768,
}.items():
    _value_panel(_label, _size)


class Qwen4DeltaRestore(Benchmark):
    """Materialize BF16 DeltaNet outputs from compressed or verbatim storage.

    Synthetic active prefixes have the real width and 64-row alignment.
    The verification interface exposes int16 views to retain NaN payloads
    and distinguish signed zeros even on older benchmark CLIs.
    """

    seed = 433
    bitwise_verification = True
    cuda_graph = True

    @staticmethod
    def inputs(device, rows, spacing):
        # For each sign, exercise all 2048 values in 0x3500..0x3cff.
        i = torch.arange(4096, dtype=torch.int32, device=device)
        line = 0x3500 + (i & 2047) - ((i >> 11) << 15)
        data = line.short().repeat(rows, 1)
        if spacing is None:
            data.view(-1)[:65536] = torch.arange(65536, device=device).short()
        elif spacing:
            data[:, ::spacing] = -32768  # out-of-range negative zero
        return data

    @staticmethod
    def compare(out, ref):
        if (
            out.dtype != torch.int16
            or ref.dtype != torch.int16
            or out.shape != ref.shape
            or not torch.equal(out, ref)
        ):
            raise RuntimeError("DeltaNet restore bit mismatch")

    @torch.inference_mode()
    def prepare(self, rows, spacing):
        mod = importlib.import_module(self.kernel.__name__ + ".checkpoint")
        self.raw = self.inputs(self.device, rows, spacing)
        self.fns = mod.membership._loaded(self.raw.device)
        if self.fns is None:
            raise RuntimeError("GB10 checkpoint kernels unavailable")
        self.packed = mod.encode(self.fns, self.raw.view(torch.bfloat16), 53)
        count = (
            65536 - 4096
            if spacing is None
            else self.raw.numel() // spacing
            if spacing
            else 0
        )
        if self.packed is None or self.packed.side.numel() != count:
            raise RuntimeError("Unexpected DeltaNet exception count")
        self.restore = mod.restore
        self.out = torch.empty_like(self.raw)
        self.ref = torch.empty_like(self.raw)
        self.params = {
            "rows": rows,
            "width": 4096,
            "exception_stride": -1 if spacing is None else spacing,
            "exception_count": count,
            "raw_bytes": self.raw.nbytes,
            "packed_bytes": self.packed.nbytes,
            "bits_sha256": Qwen4SparsePrefill.digest(self.raw),
        }
        self.invoke()
        self.compare(self.out, self.reference())

    @torch.inference_mode()
    def invoke(self):
        self.restore(self.fns, self.packed, self.out.view(torch.bfloat16))

    @torch.inference_mode()
    def reference(self):
        return self.ref.copy_(self.raw)

    def setup_all_bits(self):
        self.prepare(512, None)

    def setup_limit(self):
        self.prepare(512, 32)

    def setup_medium(self):
        self.prepare(7872, 256)

    def setup_dense(self):
        self.prepare(30400, 0)

    def setup_exceptions(self):
        self.prepare(30400, 256)

    benchmark_all_bits = benchmark_limit = benchmark_medium = invoke
    benchmark_dense = benchmark_exceptions = invoke
    verify_all_bits = verify_limit = verify_medium = reference
    verify_dense = verify_exceptions = reference


class _Update:
    """Expose one independent update to the production replay controller."""

    def __init__(self, job, index):
        self.job = weakref.proxy(job)
        self.index = index

    def replay(self):
        self.job.update(self.index)


class Qwen4BatchDelta(Benchmark):
    """Compare all consecutive BF16 outputs and the final FP32 state.

    Reset once per run, on the device and inside both timed regions. The
    setup checks all bytes independently of the CLI's default tolerance.
    """

    seed = 381
    bitwise_verification = True
    cuda_graph = True
    steps = 4

    @classmethod
    def storage(cls, slots, device, *, count=None):
        # One untyped result for the CLI, with disjoint typed subviews for
        # the state and all outputs. No concatenation or unfilled padding.
        steps = cls.steps if count is None else count
        elements = slots * 32 * 128
        size = elements * 128 * 4
        raw = torch.empty(size + elements * steps * 2, dtype=torch.uint8, device=device)
        state = raw[:size].view(torch.float32).view(slots, 32, 128, 128)
        outputs = raw[size:].view(torch.bfloat16).view(steps, slots, 32, 128)
        return raw, state, outputs

    @staticmethod
    def compare(out, ref):
        if (
            out.dtype != torch.uint8
            or ref.dtype != torch.uint8
            or out.shape != ref.shape
            or out.data_ptr() == ref.data_ptr()
            or not torch.equal(out, ref)
        ):
            raise RuntimeError("Batched DeltaNet bit mismatch")

    @torch.inference_mode()
    def prepare(
        self,
        slots,
        period,
        *,
        count=4,
        vector=False,
        pack_exponents=False,
        striped=False,
    ):
        self.steps = count

        def bf(*shape):
            return torch.randn(shape, dtype=torch.bfloat16, device=self.device)

        self.out, self.state, self.outputs = self.storage(
            slots, self.device, count=count
        )
        self.ref, self.full, self.expected = self.storage(
            slots, self.device, count=count
        )
        self.start = torch.randn_like(self.state)
        self.start[0, 0].fill_(-0.0)
        self.start[-1, 1].mul_(2.0**-118)
        self.x = bf(self.steps, slots, 1, 8192)
        self.ab = bf(self.steps, slots, 2, 32)
        self.x[0, 0, :, :128] = -0.0
        self.slots = slots
        self.period = period
        module = self.kernel
        self.coeff = module.decay._make(bf(32), bf(32))
        if self.coeff is None:
            raise RuntimeError("Missing DeltaNet decay lookup")
        tables = importlib.import_module(module.__name__ + ".tables")
        self.sigmoid = tables.lookup(self.state.device)[1]
        self.direct = module.window._batch_advance
        warps = 4 if striped else 16 if period == 8 else 8
        with module.rust_batch_state(
            period=period, warps=warps, vector=vector, pack_exponents=pack_exponents
        ):
            self.plan = module.batch_delta.plan(self.state.device)
        self.stripe = self.plan.bind(self.state)
        self.params = {
            "slots": slots,
            "steps": self.steps,
            "period": period,
            "warps": warps,
            "state_words": self.state.numel(),
            "output_words": self.outputs.numel(),
            "input_sha256": Qwen4SparsePrefill.digest(
                self.start, self.x, self.ab, self.coeff[0]
            ),
        }
        if period == 8:
            self.params["vector"] = vector
            if pack_exponents:
                self.params["pack_exponents"] = True
            self.updates = [_Update(self, i) for i in range(count)]
        self.invoke()
        self.compare(self.out, self.reference())

    def update(self, i):
        self.stripe.launch(
            self.x[i],
            self.ab[i],
            self.state,
            self.outputs[i],
            self.coeff,
            self.sigmoid,
        )

    @torch.inference_mode()
    def invoke(self):
        self.state.copy_(self.start)
        if self.period == 8:
            # Capture all command writes and the final restore, including
            # the tail of three pending updates in each 19-step workload.
            for step in self.updates:
                self.plan.replay(step)
            self.plan.finish()
            return
        for i in range(self.steps):
            # The graph invokes the same four known commands at each
            # replay. No history from the previous run can be read first.
            if self.period > 1:
                depth = i % self.period
                self.plan.command.fill_(depth + 4 * (depth + 1 == self.period))
            self.update(i)

    @torch.inference_mode()
    def reference(self):
        self.full.copy_(self.start)
        for i in range(self.steps):
            self.direct[(256, self.slots)](
                self.x[i],
                self.ab[i],
                self.full,
                self.expected[i],
                *self.coeff,
                self.sigmoid,
                num_warps=1,
                enable_fp_fusion=False,
            )
        return self.ref

    def setup_pair_full(self):
        self.prepare(2, 1)

    def setup_pair_four(self):
        self.prepare(2, 4)

    def setup_eight_full(self):
        self.prepare(8, 1)

    def setup_eight_two(self):
        self.prepare(8, 2)

    def setup_eight_four(self):
        self.prepare(8, 4)

    benchmark_pair_full = benchmark_pair_four = invoke
    benchmark_eight_full = benchmark_eight_two = benchmark_eight_four = invoke
    verify_pair_full = verify_pair_four = reference
    verify_eight_full = verify_eight_two = verify_eight_four = reference

    def setup_pair_tail(self):
        self.prepare(2, 8, count=19, vector=False)

    def setup_pair_tail_vec(self):
        self.prepare(2, 8, count=19, vector=True)

    def setup_eight_tail(self):
        self.prepare(8, 8, count=19, vector=False)

    def setup_eight_tail_vec(self):
        self.prepare(8, 8, count=19, vector=True)

    def setup_eight_long(self):
        self.prepare(8, 8, count=48, vector=False)

    def setup_eight_long_vec(self):
        self.prepare(8, 8, count=48, vector=True)

    benchmark_pair_tail = invoke
    verify_pair_tail = reference
    benchmark_pair_tail_vec = invoke
    verify_pair_tail_vec = reference
    benchmark_eight_tail = invoke
    verify_eight_tail = reference
    benchmark_eight_tail_vec = invoke
    verify_eight_tail_vec = reference
    benchmark_eight_long = invoke
    verify_eight_long = reference
    benchmark_eight_long_vec = invoke
    verify_eight_long_vec = reference

    def setup_pair_tail_bits(self):
        self.prepare(2, 8, count=19, vector=True, pack_exponents=True)

    benchmark_pair_tail_bits = invoke
    verify_pair_tail_bits = reference

    def setup_eight_tail_bits(self):
        self.prepare(8, 8, count=19, vector=True, pack_exponents=True)

    benchmark_eight_tail_bits = invoke
    verify_eight_tail_bits = reference

    def setup_eight_long_bits(self):
        self.prepare(8, 8, count=48, vector=True, pack_exponents=True)

    benchmark_eight_long_bits = invoke
    verify_eight_long_bits = reference

    def setup_five_final_vec(self):
        self.prepare(5, 8, count=15, vector=True)

    benchmark_five_final_vec = invoke
    verify_five_final_vec = reference

    def setup_five_final_bits(self):
        self.prepare(5, 8, count=15, vector=True, pack_exponents=True)

    benchmark_five_final_bits = invoke
    verify_five_final_bits = reference

    def setup_eight_final_vec(self):
        self.prepare(8, 8, count=63, vector=True)

    benchmark_eight_final_vec = invoke
    verify_eight_final_vec = reference

    def setup_eight_final_bits(self):
        self.prepare(8, 8, count=63, vector=True, pack_exponents=True)

    benchmark_eight_final_bits = invoke
    verify_eight_final_bits = reference

    def setup_pair_tail_striped(self):
        self.prepare(2, 8, count=19, vector=True, pack_exponents=True, striped=True)

    benchmark_pair_tail_striped = invoke
    verify_pair_tail_striped = reference

    def setup_eight_tail_striped(self):
        self.prepare(8, 8, count=19, vector=True, pack_exponents=True, striped=True)

    benchmark_eight_tail_striped = invoke
    verify_eight_tail_striped = reference

    def setup_eight_long_striped(self):
        self.prepare(8, 8, count=48, vector=True, pack_exponents=True, striped=True)

    benchmark_eight_long_striped = invoke
    verify_eight_long_striped = reference

    def setup_five_final_striped(self):
        self.prepare(5, 8, count=15, vector=True, pack_exponents=True, striped=True)

    benchmark_five_final_striped = invoke
    verify_five_final_striped = reference

    def setup_eight_final_striped(self):
        self.prepare(8, 8, count=63, vector=True, pack_exponents=True, striped=True)

    benchmark_eight_final_striped = invoke
    verify_eight_final_striped = reference


class Qwen4GroupedQSA(Benchmark):
    """One decode query for each of 32 independent unpadded short sequences.

    Compare the same causal positions on every path. The PyTorch reference
    explicitly slices and materializes the live KV per row. Its time includes
    those copies and is not used to estimate the gain over the old kernel.
    """

    bitwise_verification = True
    cuda_graph = True
    seed = 664

    @staticmethod
    def lengths(center):
        if not center:
            return (
                1,
                2,
                3,
                4,
                5,
                8,
                9,
                16,
                17,
                32,
                33,
                64,
                65,
                127,
                128,
                129,
                130,
                254,
                255,
                256,
                257,
                511,
                512,
                513,
                767,
                1023,
                1024,
                1025,
                1536,
                1537,
                2047,
                2048,
            )
        return tuple(center - 63 + (j * 71) % 128 for j in range(32))

    @staticmethod
    def compare(out, ref):
        if not (
            out.dtype == ref.dtype == torch.bfloat16
            and out.shape == ref.shape == (32, 1, 16, 256)
            and out.device == ref.device
            and out.data_ptr() != ref.data_ptr()
            and torch.equal(out.view(torch.int16), ref.view(torch.int16))
        ):
            raise RuntimeError("Grouped QSA bit mismatch")

    @torch.inference_mode()
    def prepare(self, center, path):
        generator = torch.Generator(device=self.device).manual_seed(self.seed)

        def data(*shape):
            return torch.randn(
                shape, generator=generator, device=self.device, dtype=torch.bfloat16
            )

        self.n = self.lengths(center)
        self.positions = torch.tensor(self.n, dtype=torch.long, device=self.device) - 1
        self.q = data(32, 1, 16, 256)
        self.k, self.v = data(32, 2, 2048, 256), data(32, 2, 2048, 256)
        if not center:
            self.q[0].fill_(-0.0)
            self.v[1].fill_(-0.0)
            self.v[6].mul_(2**-125)
            self.k[8].mul_(13.0)
            self.q[8].mul_(11.0)
        future = (
            torch.arange(2048, device=self.device)[None, None, :, None]
            > self.positions[:, None, None, None]
        )
        self.k.masked_fill_(future, float("nan"))
        self.v.masked_fill_(future, float("nan"))
        self.masks = [
            torch.ones((1, 1, 1, n), device=self.device, dtype=torch.bool)
            for n in self.n
        ]
        self.mode = path
        self.ops = self.kernel.independent
        self.ops.grouped.qualify(self.q)
        self.params = {
            "slots": 32,
            "capacity": 2048,
            "tokens": sum(self.n),
            "minimum": min(self.n),
            "maximum": max(self.n),
            "rows": 8 if path == "parts" else 32,
            "rust": path in ("rust", "long", "adjacent"),
            "output_words": 131072,
            "input_sha256": Qwen4SparsePrefill.digest(
                self.q, self.k, self.v, self.positions
            ),
        }
        if path in ("long", "adjacent"):
            self.params["cutoff"] = 512 if path == "long" else 2048
        self.invoke()
        self.compare(self.out, self.reference())
        if not torch.isfinite(self.out).all():
            raise RuntimeError("Future QSA values escaped the mask")

    @torch.inference_mode()
    def invoke(self):
        inputs = self.q, self.k, self.v, self.positions
        if self.mode in ("long", "adjacent"):
            self.out = self.ops.grouped._run(
                *inputs, rust=True, cutoff=self.params["cutoff"]
            )
        elif self.mode == "rust":
            self.out = self.ops.grouped.attend(*inputs)
        elif self.mode == "group":
            self.out = self.ops._attend(*inputs)
        else:
            self.out = torch.cat(
                [
                    self.ops._attend(*(v[i : i + 8] for v in inputs))
                    for i in range(0, 32, 8)
                ]
            )

    @torch.inference_mode()
    def reference(self):
        output = []
        for i, n in enumerate(self.n):
            y = torch.nn.functional.scaled_dot_product_attention(
                self.q[i].view(1, 2, 8, 256),
                self.k[i : i + 1, :, :n].contiguous(),
                self.v[i : i + 1, :, :n].contiguous(),
                self.masks[i],
                scale=0.0625,
            )
            output.append(y.reshape(1, 1, 16, 256))
        return torch.cat(output)

    def setup_early_parts(self):
        self.prepare(128, "parts")

    benchmark_early_parts = invoke
    verify_early_parts = reference

    def setup_early_group(self):
        self.prepare(128, "group")

    benchmark_early_group = invoke
    verify_early_group = reference

    def setup_early_rust(self):
        self.prepare(128, "rust")

    benchmark_early_rust = invoke
    verify_early_rust = reference

    def setup_middle_parts(self):
        self.prepare(384, "parts")

    benchmark_middle_parts = invoke
    verify_middle_parts = reference

    def setup_middle_group(self):
        self.prepare(384, "group")

    benchmark_middle_group = invoke
    verify_middle_group = reference

    def setup_middle_rust(self):
        self.prepare(384, "rust")

    benchmark_middle_rust = invoke
    verify_middle_rust = reference

    def setup_late_parts(self):
        self.prepare(640, "parts")

    benchmark_late_parts = invoke
    verify_late_parts = reference

    def setup_late_group(self):
        self.prepare(640, "group")

    benchmark_late_group = invoke
    verify_late_group = reference

    def setup_late_rust(self):
        self.prepare(640, "rust")

    benchmark_late_rust = invoke
    verify_late_rust = reference

    def setup_deep_parts(self):
        self.prepare(1600, "parts")

    benchmark_deep_parts = invoke
    verify_deep_parts = reference

    def setup_deep_group(self):
        self.prepare(1600, "group")

    benchmark_deep_group = invoke
    verify_deep_group = reference

    def setup_deep_rust(self):
        self.prepare(1600, "rust")

    benchmark_deep_rust = invoke
    verify_deep_rust = reference

    def setup_edges_parts(self):
        self.prepare(0, "parts")

    benchmark_edges_parts = invoke
    verify_edges_parts = reference

    def setup_edges_group(self):
        self.prepare(0, "group")

    benchmark_edges_group = invoke
    verify_edges_group = reference

    def setup_edges_rust(self):
        self.prepare(0, "rust")

    benchmark_edges_rust = invoke
    verify_edges_rust = reference

    def setup_early_long(self):
        self.prepare(128, "long")

    benchmark_early_long = invoke
    verify_early_long = reference

    def setup_middle_long(self):
        self.prepare(384, "long")

    benchmark_middle_long = invoke
    verify_middle_long = reference

    def setup_late_long(self):
        self.prepare(640, "long")

    benchmark_late_long = invoke
    verify_late_long = reference

    def setup_deep_long(self):
        self.prepare(1600, "long")

    benchmark_deep_long = invoke
    verify_deep_long = reference

    def setup_edges_long(self):
        self.prepare(0, "long")

    benchmark_edges_long = invoke
    verify_edges_long = reference

    def setup_edges_adjacent(self):
        self.prepare(0, "adjacent")

    benchmark_edges_adjacent = invoke
    verify_edges_adjacent = reference


class Qwen4ShortDelta(Benchmark):
    """One or two 64-token chunks per request, including the final state.

    Start with an already convolved BF16 QKV tensor padded to whole chunks.
    The raw FP32 decay and BF16 beta arrays have no padding. Both paths
    append every FP32 state after all valid output rows for CLI verification.
    """

    seed = 678
    bitwise_verification = True
    cuda_graph = True
    lengths: ClassVar = {
        "one8": [33, 34, 39, 40, 45, 57, 63, 64],
        "two8": [65, 66, 95, 96, 97, 108, 120, 128],
        "one16": [33, 34, 39, 40, 45, 57, 63, 64, 64, 63, 62, 61, 60, 59, 58, 57],
        "two16": [65, 66, 95, 96, 97, 108, 120, 128, 72, 65, 108, 72, 70, 73, 67, 72],
    }

    @staticmethod
    def compare(a, b):
        if (
            a.shape != b.shape
            or a.ndim != 1
            or a.dtype != torch.float32
            or b.dtype != a.dtype
            or a.device != b.device
            or a.data_ptr() == b.data_ptr()
            or not torch.equal(a.view(torch.int32), b.view(torch.int32))
        ):
            raise RuntimeError("Short DeltaNet output or state bit mismatch")

    @torch.inference_mode()
    def prepare(self, name):
        self.prefill = importlib.import_module(self.kernel.__name__ + ".prefill")
        self.short = importlib.import_module(self.kernel.__name__ + ".short_prefill")
        self.sizes = tuple(self.lengths[name])
        rows, n = len(self.sizes), sum(self.sizes)
        self.width = ((max(self.sizes) + 63) // 64) * 64
        gen = torch.Generator(device=self.device).manual_seed(self.seed)

        def bf(*shape):
            return torch.randn(
                *shape, dtype=torch.bfloat16, device=self.device, generator=gen
            )

        self.t = bf(rows, self.width, 8192)
        self.g = (
            -torch.rand(
                1, n, 32, device=self.device, generator=gen, dtype=torch.float32
            )
            * 0.15
        )
        self.beta = bf(1, n, 32).sigmoid()
        span = []
        base = 0
        for i, size in enumerate(self.sizes):
            span.extend([base, size])
            self.t[i, size:].zero_()
            self.t[i, :size:17, :2048].fill_(-0.0)
            self.t[i, 2:size:13, 2048:4096] *= 2.0**-64
            # Two half-ULPs expose the wrong cumsum tree in a short row.
            self.g[0, base : base + size, 0] = 0
            self.g[0, base, 0] = -1
            self.g[0, base + 32 : base + min(size, 34), 0] = -(2.0**-24)
            base += size
        self.span = torch.tensor(span, device=self.device, dtype=torch.int32)
        digest = hashlib.sha256()
        for item in (self.t, self.span, self.g, self.beta):
            digest.update(item.view(torch.uint8).cpu().numpy())
        self.params = {
            "rows": rows,
            "width": self.width,
            "tokens": n,
            "output_words": 4096 * n + rows * 32 * 128 * 128,
            "input_sha256": digest.hexdigest(),
        }
        self.invoke()
        gold = self.reference()
        if (
            gold.numel() != self.params["output_words"]
            or not torch.isfinite(gold).all()
        ):
            raise RuntimeError("Invalid short DeltaNet reference")
        self.compare(self.out, gold)

    @torch.inference_mode()
    def invoke(self):
        cumulative, scale = self.short.rates(self.g, self.beta, self.span, self.width)
        out, final = self.short.dispatch(self.t, cumulative, scale)
        parts = [out[i, :n].reshape(-1).float() for i, n in enumerate(self.sizes)]
        self.out = torch.cat([*parts, final.reshape(-1)])

    @torch.inference_mode()
    def reference(self):
        outputs, states = [], []
        start = 0
        for i, n in enumerate(self.sizes):
            t = self.t[i : i + 1, :n]
            q, k, v = [
                u.unflatten(-1, (-1, 128)) for u in t.split((2048, 2048, 4096), -1)
            ]
            # Each stream alone selects the pinned PyTorch cumsum tree.
            # Both triangular solves and all state products run separately.
            y, s = self.prefill._chunk(
                q,
                k,
                v,
                self.g[:, start : start + n],
                self.beta[:, start : start + n],
                None,
            )
            outputs.append(y.reshape(-1).float())
            states.append(s.reshape(-1))
            start += n
        return torch.cat([*outputs, *states])

    def setup_one8(self):
        self.prepare("one8")

    benchmark_one8 = invoke
    verify_one8 = reference

    def setup_two8(self):
        self.prepare("two8")

    benchmark_two8 = invoke
    verify_two8 = reference

    def setup_one16(self):
        self.prepare("one16")

    benchmark_one16 = invoke
    verify_one16 = reference

    def setup_two16(self):
        self.prepare("two16")

    benchmark_two16 = invoke
    verify_two16 = reference


class Qwen4DeltaDecay(Benchmark):
    """All five FP32 prep outputs with and without a global decay matrix.

    Time from the same cumulative FP32 rows. The causal convolution,
    cumulative sum and following recurrent scan are outside this scope.
    Both paths allocate an identical flat output split into disjoint
    planes. This lets the CLI compare every byte without a timed copy.
    """

    bitwise_verification = True
    cuda_graph = True
    seed = 741
    lengths: ClassVar[tuple[int, ...]] = (514, 2132, 8241, 17475, 32768)

    @staticmethod
    def compare(x, y):
        if (
            x.dtype != torch.float32
            or y.dtype != torch.float32
            or x.shape != y.shape
            or x.device != y.device
            or x.data_ptr() == y.data_ptr()
            or not torch.equal(x.view(torch.int32), y.view(torch.int32))
        ):
            raise RuntimeError("DeltaNet decay bit mismatch")

    @torch.inference_mode()
    def prepare(self, n):
        if type(n) is not int or n not in self.lengths:
            raise ValueError("Expected a pinned Qwen4 context")
        f = self.kernel.fused
        pre = self.kernel.integration.prefill
        generator = torch.Generator(device=self.device).manual_seed(self.seed)
        bf = torch.bfloat16
        raw = torch.randn(1, n, 8192, device=self.device, dtype=bf, generator=generator)
        self.q, self.k, self.v = [
            v.unflatten(-1, (-1, 128)) for v in raw.split((2048, 2048, 4096), -1)
        ]
        self.q[:, ::17].fill_(-0.0)
        self.k[:, 1::13].mul_(2.0**-61)
        self.v[:, 3::19].mul_(2.0**-122)
        self.beta = torch.rand(
            1, n, 32, device=self.device, dtype=bf, generator=generator
        )
        g = -torch.rand(
            1, n, 32, device=self.device, dtype=torch.float32, generator=generator
        )
        g[:, :, ::3] *= 0.02
        g[:, :, 1::3] *= 4.0
        g[:, :, 2::3] *= 32.0
        self.cum = pre._cumulative(g)
        if not (
            f.supported(self.q)
            and f._raw(self.q, self.k, self.v, g, self.beta)
            and f.triangle._version()
            and torch.get_float32_matmul_precision() == "highest"
            and not torch.are_deterministic_algorithms_enabled()
            and os.environ.get("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE") != "1"
            and all(f.qualified(name, raw.device) for name in (f._NAME, f._INLINE))
        ):
            raise RuntimeError("Unsupported Qwen4 DeltaNet device or precision")
        # The CLI can pass torch.device('cuda') without an ordinal.
        self.functions = f.membership._loaded(raw.device)
        self.n = n
        self.blocks = 32 * ((n + 63) // 64)
        self.sizes = [8192 * self.blocks] * 4 + [4096 * self.blocks]
        h = hashlib.sha256()
        for x in (raw, self.beta, self.cum):
            h.update(x.contiguous().view(torch.uint8).cpu().numpy())
        self.params = {
            "tokens": n,
            "ctas": self.blocks,
            "heads": 32,
            "chunk": 64,
            "output_words": sum(self.sizes),
            "removed_bytes": 4 * self.blocks * (4096 + 128),
            "input_sha256": h.hexdigest(),
        }

        self.invoke()
        materialized = self.reference()
        self.compare(self.out, materialized)
        del materialized
        # A second check against the package's normal (non-benchmark)
        # layout. Keys and values have [128,64] backing, reported as
        # transposed views. Never canonicalize signs or omit padding.
        banks = f._inline_launch(
            self.functions[f._INLINE], self.q, self.k, self.v, self.beta, self.cum
        )
        for i, (plane, expected) in enumerate(
            zip(self.out.split(self.sizes), banks, strict=True)
        ):
            raw = expected.transpose(-1, -2) if i in (2, 3) else expected
            self.compare(plane, raw.view(-1))
            if not torch.isfinite(plane).all():
                raise RuntimeError("Nonfinite DeltaNet fixture")

    def _compute(self, inline):
        f = self.kernel.fused
        storage = self.cum.new_empty(sum(self.sizes))
        q, k, keys, values, intra = storage.split(self.sizes)
        if inline:
            factors = (self.cum,)
        else:
            pair, mq, mk = self.kernel.integration.prefill._multipliers(self.cum)
            factors = (mq, mk, pair)
        name = f._INLINE if inline else f._NAME
        f.membership._launch(
            self.functions[name],
            self.blocks,
            256,
            self.q,
            self.k,
            self.v,
            self.beta,
            q,
            k,
            keys,
            values,
            *factors,
            intra,
            control=self.n,
        )
        return storage

    @torch.inference_mode()
    def invoke(self):
        self.out = self._compute(True)

    @torch.inference_mode()
    def reference(self):
        return self._compute(False)


def _decay_workload(n):
    def setup(self):
        self.prepare(n)

    case = "p" + str(n)
    setattr(Qwen4DeltaDecay, "setup_" + case, setup)
    setattr(Qwen4DeltaDecay, "benchmark_" + case, Qwen4DeltaDecay.invoke)
    setattr(Qwen4DeltaDecay, "verify_" + case, Qwen4DeltaDecay.reference)


for _n in Qwen4DeltaDecay.lengths:
    _decay_workload(_n)


class Qwen4PairedQSA(Benchmark):
    """Time both 16-step QSA verifiers at the same live prefix.

    Use one 32K reservation even when the live prefix is short. Generate
    the ranked masks once, outside timing. Both paths include the safety
    scan of the queries, per-row read selection, QK, online softmax,
    value products and final FP32 reduction. No model files are required.
    """

    bitwise_verification = True
    cuda_graph = True
    seed = 741
    lengths: ClassVar[tuple[int, ...]] = (
        128,
        1024,
        2049,
        4111,
        6144,
        8192,
        16422,
        32768,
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
            raise RuntimeError("Paired QSA bit mismatch")

    @torch.inference_mode()
    def prepare(self, n, paired):
        if type(n) is not int or n not in self.lengths or type(paired) is not bool:
            raise ValueError("Expected a pinned Qwen4 length and query mode")
        layer = self.kernel.causal
        self.suffix = layer.suffix
        gen = torch.Generator(device=self.device).manual_seed(self.seed)
        d, cap = 16, 32768

        def bf(*shape):
            return torch.randn(
                *shape, device=self.device, dtype=torch.bfloat16, generator=gen
            )

        q = bf(d, 1, 16, 256)
        k, v = bf(1, 2, cap, 256), bf(1, 2, cap, 256)
        device = q.device
        if (
            not self.suffix.supported(q)
            or torch.are_deterministic_algorithms_enabled()
            or not all(
                self.suffix.qualified(m, device) for m in ("suffix", "paired_suffix")
            )
        ):
            raise RuntimeError("Expected the qualified GB10 sparse verifier")
        self.f = self.suffix.membership._loaded(device)
        positions = torch.arange(n - d, n, device=device)
        masks = layer.selection(bf(d, 1, 4, 128), bf(1, cap // 4, 128), positions)
        k[:, :, n:] = torch.nan
        v[:, :, n:] = torch.nan
        bad = masks.new_empty((cap,))
        self.suffix.watch.mark(k, v, bad, None, cap)
        self.inputs = q, k, v, positions, masks, bad
        self.paired = paired
        h = hashlib.sha256()
        for x in self.inputs:
            h.update(x.contiguous().view(torch.uint8).cpu().numpy())
        self.params = {
            "keys": n,
            "capacity": cap,
            "queries": d,
            "query_heads": 16,
            "kv_heads": 2,
            "grid_pairs": 8 if paired else 0,
            "tile_launches": 2 if paired else 16,
            "output_elements": d * 16 * 256,
            "input_sha256": h.hexdigest(),
        }
        self.invoke()
        other = self.reference()
        self.compare(self.out, other)
        # A third check uses the independent segmented path. No reference
        # calculation enters the timed CUDA graph.
        self.compare(self.out, layer.attend(q, k, v, positions, masks))
        if not torch.isfinite(self.out).all():
            raise RuntimeError("A future key or value affected the output")

    @torch.inference_mode()
    def invoke(self):
        self.out = self.suffix._apply(self.f, *self.inputs, paired=self.paired)

    @torch.inference_mode()
    def reference(self):
        return self.suffix._apply(self.f, *self.inputs, paired=not self.paired)


def _suffix_workload(n, paired):
    def setup(self):
        self.prepare(n, paired)

    case = ("pair" if paired else "single") + str(n)
    setattr(Qwen4PairedQSA, "setup_" + case, setup)
    setattr(Qwen4PairedQSA, "benchmark_" + case, Qwen4PairedQSA.invoke)
    setattr(Qwen4PairedQSA, "verify_" + case, Qwen4PairedQSA.reference)


for _n in Qwen4PairedQSA.lengths:
    for _paired in (False, True):
        _suffix_workload(_n, _paired)


class Qwen4LeafDelta(Benchmark):
    """Compare independent paths with a shared stem in one Gated DeltaNet layer.

    The tens digit counts parent steps and the ones digit counts children.
    Both candidates read prefiltered BF16 Q/K/V and a common FP32 state.
    Both gather the ordered, deduplicated output and FP32 transition bytes.
    Convolution, mask construction, commitment and sampling are excluded.
    """

    bitwise_verification = True
    cuda_graph = True
    seed = 903
    shapes: ClassVar[tuple[int, ...]] = (12, 22, 32, 42, 52, 62, 17, 44)

    @staticmethod
    def compare(a, b):
        if (
            a.dtype != torch.uint8
            or b.dtype != torch.uint8
            or a.shape != b.shape
            or a.device != b.device
            or a.data_ptr() == b.data_ptr()
            or not torch.equal(a, b)
        ):
            raise RuntimeError("DeltaNet leaf bit mismatch")

    def _plan(self, fork, x, ab):
        s, count = self.stem, self.count
        n = s + count
        if fork:
            xs = [x]
            rates = [ab]
            select = list(range(n))
        else:
            xs = [torch.cat((x[:s], x[i : i + 1])) for i in range(s, n)]
            rates = [torch.cat((ab[:s], ab[i : i + 1])) for i in range(s, n)]
            select = list(range(s)) + [i * (s + 1) + s for i in range(count)]
        width = len(xs[0])
        outputs = x.new_empty(len(xs) * width, 32, 128)
        # The last three floats are alignment padding and stay zero.
        records = self.state.new_zeros(len(xs) * width, 32, 260)
        order = torch.tensor(select, device=x.device, dtype=torch.long)
        jobs = list(
            zip(xs, rates, outputs.split(width), records.split(width), strict=True)
        )
        buf = x.new_empty(n * (8192 + 32 * 260 * 4), dtype=torch.uint8)
        scores = buf[: n * 8192].view(torch.bfloat16).reshape(n, 32, 128)
        factors = buf[n * 8192 :].view(torch.float32).reshape(n, 32, 260)
        return jobs, order, outputs, records, buf, scores, factors

    @torch.inference_mode()
    def prepare(self, key, fork):
        if type(key) is not int or key not in self.shapes or type(fork) is not bool:
            raise ValueError("Unknown DeltaNet branch shape")
        self.stem, self.count = divmod(key, 10)
        n = self.stem + self.count
        self.fork = fork
        rng = torch.Generator(device=self.device).manual_seed(self.seed + key)

        def bf(*shape):
            return torch.randn(
                shape, device=self.device, dtype=torch.bfloat16, generator=rng
            )

        x = bf(n, 1, 8192)
        ab = bf(n, 2, 32)
        x[:, :, 0:128] = -0.0
        self.state = torch.randn((1, 32, 128, 128), device=self.device, generator=rng)
        self.state[0, 0].mul_(2**-120)
        start = self.state.clone()
        m = self.kernel
        self.coeff = m.decay._make(bf(32), bf(32))
        self.sigmoid = m.tables.lookup(x.device)[1]
        self.funcs = (
            m.verify._binding(x, self.coeff, self.sigmoid)
            if self.coeff is not None
            else None
        )
        if self.funcs is None or not m.verify.qualified("leaf_window", x.device):
            raise RuntimeError("Expected a qualified GB10 leaf verifier")
        self.plans = [self._plan(k, x, ab) for k in (False, True)]
        self.params = {
            "stem": self.stem,
            "children": self.count,
            "output_words": 4096 * n,
            "transition_words": 32 * 257 * n,
            "launches": 1 if fork else self.count,
            "steps": n if fork else (self.stem + 1) * self.count,
            "input_sha256": Qwen4SparsePrefill.digest(
                x, ab, start, self.coeff[0], self.coeff[1], self.sigmoid
            ),
        }
        self.invoke()
        self.compare(self.out, self.reference())
        self.compare(start.view(torch.uint8), self.state.view(torch.uint8))

    def _run(self, fork):
        jobs, order, outputs, records, buf, scores, factors = self.plans[int(fork)]
        for x, ab, out, rec in jobs:
            self.kernel.verify._launch(
                self.funcs,
                x,
                ab,
                self.state,
                out,
                rec,
                *self.coeff,
                self.sigmoid,
                stem=self.stem if fork else 0,
            )
        torch.index_select(outputs, 0, order, out=scores)
        torch.index_select(records, 0, order, out=factors)
        return buf

    @torch.inference_mode()
    def invoke(self):
        self.out = self._run(self.fork)

    @torch.inference_mode()
    def reference(self):
        return self._run(not self.fork)


def _leaf_delta_workload(key, fork):
    def setup(self):
        self.prepare(key, fork)

    case = ("fork" if fork else "split") + str(key)
    setattr(Qwen4LeafDelta, "setup_" + case, setup)
    setattr(Qwen4LeafDelta, "benchmark_" + case, Qwen4LeafDelta.invoke)
    setattr(Qwen4LeafDelta, "verify_" + case, Qwen4LeafDelta.reference)


for _key in Qwen4LeafDelta.shapes:
    for _fork in (False, True):
        _leaf_delta_workload(_key, _fork)


class Qwen4WindowCommit(Benchmark):
    """Replay one slot's first ten speculative commits across 30 DeltaNet layers.

    Counts are from pp512-p{4,8}-r1, slot 0. The filtered activations,
    initial FP32 states and coefficients are synthetic. Verification
    includes every candidate, including rejected rows, plus every final
    FP32 state byte. Both implementations pay the same device reset.
    """

    seed = 787
    bitwise_verification = True
    cuda_graph = True
    layers = 30
    takes: ClassVar[dict[str, tuple[int, ...]]] = {
        "w3_c4": (2, 2, 4, 3, 4, 5, 2, 8, 8, 6),
        "w3_c8": (2, 2, 4, 3, 4, 4, 3, 4, 4, 4),
        "bf16_c4": (1, 1, 2, 4, 3, 4, 5, 2, 8, 8),
        "bf16_c8": (1, 1, 2, 4, 3, 4, 4, 3, 4, 4),
    }

    @torch.inference_mode()
    def prepare(self, key, buffered):
        self.steps = self.takes[key]
        self.n = 8 if key.endswith("4") else 4
        n = self.n
        limit = 16 if n == 8 else 12
        m = self.kernel

        def bf(*shape):
            return torch.randn(shape, device=self.device, dtype=torch.bfloat16)

        layout = (len(self.steps), self.layers)
        self.out, self.state, y = Qwen4BatchDelta.storage(
            self.layers, self.device, count=n * len(self.steps)
        )
        self.ref, self.full, z = Qwen4BatchDelta.storage(
            self.layers, self.device, count=n * len(self.steps)
        )
        self.y = y.view(*layout, n, 32, 128)
        self.z = z.view_as(self.y)
        self.start = torch.randn_like(self.state)
        self.start[0, 0].fill_(-0.0)
        self.start[-1, 1].mul_(2.0**-118)
        self.x = bf(*layout, n, 1, 8192)
        self.x[0, :, :, :, :128] = -0.0
        self.ab = bf(*layout, n, 2, 32)
        self.coeff = m.decay._make(bf(32), bf(32))
        if self.coeff is None:
            raise RuntimeError("Missing DeltaNet decay lookup")
        tables = importlib.import_module(m.__name__ + ".tables")
        self.sigmoid = tables.lookup(self.state.device)[1]
        self.live = self.state.split(1)
        self.base = self.full.split(1)
        self.buf = m.verify._Pending(self.live, n, limit) if buffered else None
        self.records = self.state.new_empty(self.layers, n, 32, 260)
        self.oracle = torch.empty_like(self.records)
        self.params = {
            "trace": key,
            "takes": list(self.steps),
            "rows": n,
            "layers": self.layers,
            "limit": limit if buffered else 0,
            "state_words": self.state.numel(),
            "output_words": self.y.numel(),
            "input_sha256": Qwen4SparsePrefill.digest(
                self.start, self.x, self.ab, self.coeff[0]
            ),
        }
        self.invoke()
        Qwen4BatchDelta.compare(self.out, self.reference())

    @torch.inference_mode()
    def invoke(self):
        m = self.kernel
        self.state.copy_(self.start)
        if self.buf is not None:
            self.buf.reset()
        with m.rust_window() as calls:
            for t, take in enumerate(self.steps):
                for j, state in enumerate(self.live):
                    if not m.verify.advance(
                        self.x[t, j],
                        self.ab[t, j],
                        state,
                        self.y[t, j],
                        self.records[j] if self.buf is None else None,
                        self.coeff,
                        self.sigmoid,
                        buffer=self.buf,
                    ):
                        raise RuntimeError("Expected the pinned CUDA Rust verifier")
                if self.buf is not None:
                    self.buf.accept(take)
                else:
                    for j, state in enumerate(self.live):
                        m.window.commit(state, self.records[j], take)
            if self.buf is not None:
                self.buf.finish()
        label = f"defer{self.n}" if self.buf is not None else "verify8"
        if calls != {label: len(self.steps) * self.layers}:
            raise RuntimeError("Unexpected recurrence dispatch")

    @torch.inference_mode()
    def reference(self):
        m = self.kernel
        self.full.copy_(self.start)
        for t, take in enumerate(self.steps):
            for j, state in enumerate(self.base):
                m.window._advance[(256,)](
                    self.x[t, j],
                    self.ab[t, j],
                    state,
                    self.z[t, j],
                    self.oracle[j],
                    *self.coeff,
                    self.sigmoid,
                    16,
                    self.n,
                    True,
                    num_warps=1,
                    enable_fp_fusion=False,
                )
            for j, state in enumerate(self.base):
                m.window.commit(state, self.oracle[j], take)
        return self.ref

    def setup_w3_c4(self):
        self.prepare("w3_c4", False)

    benchmark_w3_c4 = invoke
    verify_w3_c4 = reference

    def setup_w3_c4_buffered(self):
        self.prepare("w3_c4", True)

    benchmark_w3_c4_buffered = invoke
    verify_w3_c4_buffered = reference

    def setup_w3_c8(self):
        self.prepare("w3_c8", False)

    benchmark_w3_c8 = invoke
    verify_w3_c8 = reference

    def setup_w3_c8_buffered(self):
        self.prepare("w3_c8", True)

    benchmark_w3_c8_buffered = invoke
    verify_w3_c8_buffered = reference

    def setup_bf16_c4(self):
        self.prepare("bf16_c4", False)

    benchmark_bf16_c4 = invoke
    verify_bf16_c4 = reference

    def setup_bf16_c4_buffered(self):
        self.prepare("bf16_c4", True)

    benchmark_bf16_c4_buffered = invoke
    verify_bf16_c4_buffered = reference

    def setup_bf16_c8(self):
        self.prepare("bf16_c8", False)

    benchmark_bf16_c8 = invoke
    verify_bf16_c8 = reference

    def setup_bf16_c8_buffered(self):
        self.prepare("bf16_c8", True)

    benchmark_bf16_c8_buffered = invoke
    verify_bf16_c8_buffered = reference


class Qwen4RaggedDelta(Benchmark):
    """After convolution. Check every live BF16 output and final FP32 state.

    One independent call per prompt, one compact scan, or the same scan
    with a guarded first-chunk shortcut. The first two shapes follow the
    4- and 8-slot Korean/public cohort. All tensor values are synthetic.
    """

    seed = 1245
    bitwise_verification = True
    cuda_graph = True
    lengths: ClassVar = {
        "front4": [75, 72, 50, 75],
        "mixed8": [75, 72, 50, 75, 46, 46, 69, 52],
        "one8": [33, 34, 39, 40, 45, 57, 63, 64],
        "two8": [65, 66, 95, 96, 97, 108, 120, 128],
        "mixed16": [33, 65, 64, 66, 95, 96, 97, 40, 34, 57, 108, 63, 120, 127, 45, 128],
    }
    compare = staticmethod(Qwen4ShortDelta.compare)

    @torch.inference_mode()
    def prepare(self, case):
        self.mode, group = case.split("_")
        self.sizes = tuple(self.lengths[group])
        self.short = importlib.import_module(self.kernel.__name__ + ".short_prefill")
        self.prefill = importlib.import_module(self.kernel.__name__ + ".prefill")
        gen = torch.Generator(device=self.device).manual_seed(self.seed)
        count = sum((n + 63) // 64 for n in self.sizes)
        total = sum(self.sizes)
        self.t = torch.randn(
            (count * 64, 8192), device=self.device, dtype=torch.bfloat16, generator=gen
        )
        self.g = (
            -torch.rand(
                (1, total, 32), device=self.device, dtype=torch.float32, generator=gen
            )
            * 0.125
        )
        self.beta = torch.randn(
            (1, total, 32), device=self.device, dtype=torch.bfloat16, generator=gen
        ).sigmoid()
        triples = []
        self.offsets = []
        base = first = 0
        for n in self.sizes:
            chunks = (n + 63) // 64
            triples.append((base, n, first))
            start = first * 64
            self.offsets.append(start)
            row = self.t[start : start + 64 * chunks]
            row[n:].zero_()
            row[:n:7, :2048] = -0.0
            row[1:n:11, 2048:4096] *= 2.0**-66
            self.g[0, base : base + n, 0] = 0
            self.g[0, base, 0] = -1
            self.g[0, base + 32 : base + min(n, 34), 0] = -(2.0**-24)
            base += n
            first += chunks
        self.span = torch.tensor(
            triples, device=self.device, dtype=torch.int32
        ).flatten()
        self.count = count
        self.live = list(zip(self.offsets, self.sizes, strict=True))
        digest = hashlib.sha256()
        for item in (self.t, self.g, self.beta, self.span):
            digest.update(item.view(torch.uint8).cpu().numpy())
        gold = self.reference()
        self.params = {
            "rows": len(self.sizes),
            "tokens": total,
            "chunks": count,
            "output_words": 4096 * total + len(self.sizes) * 32 * 128 * 128,
            "input_sha256": digest.hexdigest(),
            "reference_sha256": hashlib.sha256(
                gold.view(torch.uint8).cpu().numpy()
            ).hexdigest(),
        }
        if not gold.isfinite().all() or gold.numel() != self.params["output_words"]:
            raise RuntimeError("Invalid ragged DeltaNet reference")
        self.invoke()
        self.compare(self.out, gold)

    @torch.inference_mode()
    def reference(self):
        outputs, states = [], []
        base = 0
        for start, n in self.live:
            t = self.t[None, start : start + n]
            q, k, v = [
                raw.unflatten(-1, (-1, 128)) for raw in t.split((2048, 2048, 4096), -1)
            ]
            y, state = self.prefill._chunk(
                q, k, v, self.g[:, base : base + n], self.beta[:, base : base + n], None
            )
            outputs.append(y.reshape(-1).float())
            states.append(state.reshape(-1))
            base += n
        return torch.cat([*outputs, *states])

    @torch.inference_mode()
    def invoke(self):
        if self.mode == "serial":
            self.out = self.reference()
            return
        cum, scale = self.short.rates_rows(self.g, self.beta, self.span, self.count)
        out, final = self.short.dispatch_rows(
            self.t.view(self.count, 64, 8192),
            cum,
            scale,
            self.span,
            skip_zero=self.mode in ("start", "skip", "flat"),
            tokens=self.g.size(1) if self.mode == "flat" else None,
        )
        flat = out.flatten(0, 1)
        if self.mode in ("padded", "skip", "flat"):
            # Match the production wide-to-live copy before formatting
            # the output and state for the common CLI comparison.
            if self.mode != "flat":
                flat = torch.cat([flat[start : start + n] for start, n in self.live])
            self.out = torch.cat((flat.reshape(-1).float(), final.reshape(-1)))
            return
        parts = [flat[start : start + n].reshape(-1).float() for start, n in self.live]
        self.out = torch.cat([*parts, final.reshape(-1)])

    def setup_serial_front4(self):
        self.prepare("serial_front4")

    benchmark_serial_front4 = invoke
    verify_serial_front4 = reference

    def setup_rows_front4(self):
        self.prepare("rows_front4")

    benchmark_rows_front4 = invoke
    verify_rows_front4 = reference

    def setup_start_front4(self):
        self.prepare("start_front4")

    benchmark_start_front4 = invoke
    verify_start_front4 = reference

    def setup_serial_mixed8(self):
        self.prepare("serial_mixed8")

    benchmark_serial_mixed8 = invoke
    verify_serial_mixed8 = reference

    def setup_rows_mixed8(self):
        self.prepare("rows_mixed8")

    benchmark_rows_mixed8 = invoke
    verify_rows_mixed8 = reference

    def setup_start_mixed8(self):
        self.prepare("start_mixed8")

    benchmark_start_mixed8 = invoke
    verify_start_mixed8 = reference

    def setup_serial_one8(self):
        self.prepare("serial_one8")

    benchmark_serial_one8 = invoke
    verify_serial_one8 = reference

    def setup_rows_one8(self):
        self.prepare("rows_one8")

    benchmark_rows_one8 = invoke
    verify_rows_one8 = reference

    def setup_start_one8(self):
        self.prepare("start_one8")

    benchmark_start_one8 = invoke
    verify_start_one8 = reference

    def setup_serial_two8(self):
        self.prepare("serial_two8")

    benchmark_serial_two8 = invoke
    verify_serial_two8 = reference

    def setup_rows_two8(self):
        self.prepare("rows_two8")

    benchmark_rows_two8 = invoke
    verify_rows_two8 = reference

    def setup_start_two8(self):
        self.prepare("start_two8")

    benchmark_start_two8 = invoke
    verify_start_two8 = reference

    def setup_serial_mixed16(self):
        self.prepare("serial_mixed16")

    benchmark_serial_mixed16 = invoke
    verify_serial_mixed16 = reference

    def setup_rows_mixed16(self):
        self.prepare("rows_mixed16")

    benchmark_rows_mixed16 = invoke
    verify_rows_mixed16 = reference

    def setup_start_mixed16(self):
        self.prepare("start_mixed16")

    benchmark_start_mixed16 = invoke
    verify_start_mixed16 = reference


def _flat_delta_workload(key):
    cls = Qwen4RaggedDelta

    def setup(self):
        self.prepare(key)

    setattr(cls, "setup_" + key, setup)
    setattr(cls, "benchmark_" + key, cls.invoke)
    setattr(cls, "verify_" + key, cls.reference)


for _group in Qwen4RaggedDelta.lengths:
    for _path in ("padded", "skip", "flat"):
        _flat_delta_workload(_path + "_" + _group)
