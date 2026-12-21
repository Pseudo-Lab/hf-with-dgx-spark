"""Fused prefill inside the private, version-checked GB10 stream.

Every permutation is constructed by the private sort, schedule or prompt scan.
It is never supplied by the caller. A token still gets its eight routed
expert products in router order, each rounded to BF16 before the FP32 sum.
"""

import ctypes
from contextlib import contextmanager
from contextvars import ContextVar
from functools import cache
from pathlib import Path

import torch

from . import residual_norm

_ACTIVE = ContextVar("gb10_front", default=None)
_PROMPTS = ContextVar("gb10_prompt_lengths", default=None)
_ROW_CACHE = ContextVar("gb10_expert_rows", default=None)
_WATCH = ContextVar("gb10_front_observations", default=None)
_PENDING = ContextVar("gb10_prefill_checks", default=None)
_DEVICE_PLAN = ContextVar("gb10_device_plan", default=False)
_NARROW_INT8 = ContextVar("gb10_narrow_int8", default=False)
_W3_NARROW = ContextVar("gb10_w3_narrow", default=False)
_W3_REUSE = ContextVar("gb10_w3_reuse", default=False)
_W3_COLUMNS = ContextVar("gb10_w3_columns", default=None)
_W3_TILE_VECTORS = ContextVar("gb10_w3_tile_vectors", default=False)
_W3_VECTORS = ContextVar("gb10_w3_vectors", default=False)
_W3_SINGLE_DOWN = ContextVar("gb10_w3_single_down", default=False)
_W3_ROUTES = ContextVar("gb10_w3_routes", default=False)
_W3_TILE = ContextVar("gb10_w3_tile", default=None)
_TILE_KINDS = ("w3", "w3_planar", "w3_roll", "w3_roll_fp32")


_PAIRED_PANEL = ContextVar("gb10_paired_panel", default=False)
_MIXED_PANEL = ContextVar("gb10_mixed_panel", default=False)


_LINKED_VOCAB = ContextVar("gb10_linked_vocab", default=False)


_LINKED_LAYOUT = ContextVar("gb10_linked_layout", default=None)
_PREPARED_INT8 = ContextVar("gb10_prepared_int8", default=False)
_LINKED_STATE = ContextVar("gb10_linked_state", default=False)
_LINKED_ROWS = ContextVar("gb10_linked_rows", default=None)


@contextmanager
def linked_rows(mode):
    """Batch text RoPE and optionally fuse 79 private residual/RMSNorm pairs."""
    if mode is not None and (type(mode) is not str or mode not in ("rope", "fused")):
        raise ValueError("Expected rope or fused, or None to disable")
    saved = _LINKED_ROWS.set(mode)
    try:
        yield
    finally:
        _LINKED_ROWS.reset(saved)


_LINKED_QSA = ContextVar("gb10_linked_qsa", default=False)
_QSA_BANDS = ContextVar("gb10_qsa_bands", default=False)
_FIXED_QSA = ContextVar("gb10_fixed_qsa", default=None)


_LINKED_BF16 = ContextVar("gb10_linked_bf16", default=False)
_BF16_PANEL = ContextVar("gb10_bf16_panel", default="standard")


@contextmanager
def linked_bf16(enabled=True, *, layout="standard"):
    """Share lossless attention projections in 128-position captures."""
    if type(enabled) is not bool:
        raise TypeError("linked_bf16 expects a Boolean")
    if type(layout) is not str or layout not in ("standard", "compact", "prepared"):
        raise ValueError("Expected standard, compact or prepared BF16 panels")
    if not enabled and layout != "standard":
        raise ValueError("The BF16 panel choice needs linked BF16")
    saved = _LINKED_BF16.set(enabled)
    panel = _BF16_PANEL.set(layout)
    try:
        yield
    finally:
        _BF16_PANEL.reset(panel)
        _LINKED_BF16.reset(saved)


_REUSE_PREFLIGHT = ContextVar("gb10_reuse_preflight", default=None)
_SHARED_PREFLIGHT = ContextVar("gb10_shared_preflight", default=False)
_FAST_PREFLIGHT = ContextVar("gb10_fast_preflight", default=False)
_DEVICE_PREFLIGHT = ContextVar("gb10_device_preflight", default=False)
_LINKED_COMMIT = ContextVar("gb10_linked_commit", default=False)
_RANKED_JOBS = ContextVar("gb10_ranked_jobs", default=False)
_EXPERT_MAJOR = ContextVar("gb10_expert_major", default=False)
_JOB_WIDTH = ContextVar("gb10_job_width", default=32)
_BF16_JOB_VECTORS = ContextVar("gb10_bf16_job_vectors", default=False)


@contextmanager
def ranked_jobs(*, expert_major=False, width=32, bf16_vectors=False):
    """Check the job table once, then use it for wide verification only."""
    from cuda.bindings import driver as cu

    from . import ranked_routes

    dev = torch.device("cuda", torch.cuda.current_device())
    status, context = cu.cuCtxGetCurrent()
    if (
        status != cu.CUresult.CUDA_SUCCESS
        or not int(context)
        or torch.cuda.is_current_stream_capturing()
    ):
        raise RuntimeError("Prepare ranked jobs outside graph capture")
    if type(expert_major) is not bool:
        raise TypeError("Expected a boolean expert-major option")
    ranked_routes._name(256, expert_major, width)
    if type(bf16_vectors) is not bool:
        raise TypeError("Expected a boolean BF16 activation layout")
    if bf16_vectors and (expert_major or width != 32):
        raise ValueError("Vector inputs require ranked 32-slot jobs")
    ranked_routes._check(int(context), dev, expert_major, width)
    if bf16_vectors:
        from . import exponent

        exponent._check_vector_jobs(int(context), dev)
    layout = _BF16_JOB_VECTORS.set(bf16_vectors)
    span = _JOB_WIDTH.set(width)
    order = _EXPERT_MAJOR.set(expert_major)
    token = _RANKED_JOBS.set(True)
    try:
        yield
    finally:
        _RANKED_JOBS.reset(token)
        _EXPERT_MAJOR.reset(order)
        _JOB_WIDTH.reset(span)
        _BF16_JOB_VECTORS.reset(layout)


@contextmanager
def linked_commit():
    """Commit private linked tables with one Rust grid per accepted prefix."""
    token = _LINKED_COMMIT.set(True)
    try:
        yield
    finally:
        _LINKED_COMMIT.reset(token)


@contextmanager
def reuse_preflight(*, shared=False, device=False, fast=False):
    """Check every rollback. Optionally share one reference across wide graphs."""
    if type(shared) is not bool:
        raise TypeError("Pass a bool for the shared preflight option")
    if type(device) is not bool or (device and not shared):
        raise ValueError("Device comparisons need shared preflight")
    if type(fast) is not bool or (fast and not device):
        raise ValueError("One status read per prefix requires device comparisons")
    trace = []
    combine = _FAST_PREFLIGHT.set(fast)
    checking = _DEVICE_PREFLIGHT.set(device)
    mode = _SHARED_PREFLIGHT.set(shared)
    saved = _REUSE_PREFLIGHT.set(trace)
    try:
        yield trace
    finally:
        _REUSE_PREFLIGHT.reset(saved)
        _SHARED_PREFLIGHT.reset(mode)
        _DEVICE_PREFLIGHT.reset(checking)
        _FAST_PREFLIGHT.reset(combine)


@contextmanager
def linked_qsa(enabled=True, *, bands=False, fixed=None):
    """Capture paired queries as well as the long-context graph."""
    if type(enabled) is not bool:
        raise TypeError("linked_qsa expects a Boolean")
    if type(bands) is not bool or (bands and not enabled):
        raise ValueError("Length bands require paired QSA")
    if fixed is not None and (
        type(fixed) is not int or fixed not in (4, 8) or bands or not enabled
    ):
        raise ValueError("Fixed QSA requires one compact group of four or eight")
    selected = _FIXED_QSA.set(fixed)
    track = _QSA_BANDS.set(bands)
    saved = _LINKED_QSA.set(enabled)
    try:
        yield
    finally:
        _LINKED_QSA.reset(saved)
        _QSA_BANDS.reset(track)
        _FIXED_QSA.reset(selected)


@contextmanager
def linked_state(enabled=True):
    """Capture private checkpoints straight from 16-row recurrence registers."""
    if type(enabled) is not bool:
        raise TypeError("linked_state expects a Boolean")
    saved = _LINKED_STATE.set(enabled)
    try:
        yield
    finally:
        _LINKED_STATE.reset(saved)


@contextmanager
def linked_attention(layout, *, prepared=False):
    """Use one projection for 128 positions, retaining causal state stripes.

    Applies only to linked 128-row graph capture. Smaller linked panels
    continue to use mixed 32-row projections. Never combines caches.
    """
    if type(layout) is not str or layout not in ("interleaved", "quad"):
        raise ValueError("Expected interleaved or quad attention")
    if type(prepared) is not bool or (prepared and layout != "quad"):
        raise ValueError("Only the 128-position quad layout supports prepared INT8")
    with paired_panel(mixed=True):
        signed = _PREPARED_INT8.set(prepared)
        saved = _LINKED_LAYOUT.set(layout)
        try:
            yield
        finally:
            _LINKED_LAYOUT.reset(saved)
            _PREPARED_INT8.reset(signed)


_LINKED_SHARED = ContextVar("gb10_linked_shared", default=False)


@contextmanager
def linked_shared(enabled=True):
    """Group the shared expert and router during linked suffix capture only."""
    if type(enabled) is not bool:
        raise TypeError("linked_shared expects a Boolean")
    token = _LINKED_SHARED.set(enabled)
    try:
        yield
    finally:
        _LINKED_SHARED.reset(token)


_LINKED_EXPERTS = ContextVar("gb10_linked_experts", default=None)


@contextmanager
def linked_experts(layout):
    """Choose one layout when constructing linked 32/64/128-row graphs.

    Compact keeps the original expert arithmetic. Vector, column and reuse
    require cyclic W3. Reuse keeps the column layout and visits two tiles
    per up-projection block at width 128. Neither the prompt pass nor
    single-row decode sees the alternative gathering operation.
    """
    if layout is not None and (
        type(layout) is not str
        or layout not in ("compact", "vector", "column", "reuse")
    ):
        raise ValueError("Expected compact, vector, column or reuse for linked experts")
    token = _LINKED_EXPERTS.set(layout)
    try:
        yield
    finally:
        _LINKED_EXPERTS.reset(token)


_LINKED_VOCAB128 = ContextVar("gb10_linked_vocab128", default=False)
_PREPARED_VOCAB = ContextVar("gb10_prepared_vocab", default=False)


@contextmanager
def linked_vocab128(enabled=True, *, prepared=False):
    """Capture one full W4 or lossless vocabulary grid for 128 adjacent positions.

    Also enables the corresponding 32-row head for shorter linked verifiers.
    Ordinary batch graphs and the shortlist remain separate.
    """
    if type(enabled) is not bool or type(prepared) is not bool:
        raise TypeError("linked_vocab128 expects Boolean arguments")
    if prepared and not enabled:
        raise ValueError("Preparation needs linked_vocab128")
    with linked_vocab32(enabled or _LINKED_VOCAB.get()):
        saved = _LINKED_VOCAB128.set(enabled)
        flag = _PREPARED_VOCAB.set(prepared)
        try:
            yield
        finally:
            _PREPARED_VOCAB.reset(flag)
            _LINKED_VOCAB128.reset(saved)


@contextmanager
def linked_vocab32(enabled=True):
    """Capture unscreened 32/64/128-token verifier heads in 32-row groups.

    Use inside one graph-build scope. Each ID still has all 248,320
    scores in its original sequence order. No effect on short widths,
    prefill, or independent request queues.
    """
    if type(enabled) is not bool:
        raise ValueError("Expected a boolean linked vocabulary setting")
    saved = _LINKED_VOCAB.set(enabled)
    try:
        yield
    finally:
        _LINKED_VOCAB.reset(saved)


@contextmanager
def paired_panel(enabled=True, *, mixed=False):
    """Read each input vector for two attention outputs in a 32-row panel.

    Set before graph capture. Only affects packed signed-byte attention
    on 29..32 rows, including a final panel padded to 32. Replaying the
    resulting graph doesn't access the context variable or the reference.
    mixed=True consumes BF16 operands directly with FP32 FMA accumulation.
    """
    if type(enabled) is not bool:
        raise ValueError("Expected a boolean attention panel setting")
    if type(mixed) is not bool or (mixed and not enabled):
        raise ValueError("Mixed BF16 operands require a paired INT8 panel")
    token = _PAIRED_PANEL.set(enabled)
    saved = _MIXED_PANEL.set(mixed)
    try:
        yield
    finally:
        _MIXED_PANEL.reset(saved)
        _PAIRED_PANEL.reset(token)


@contextmanager
def w3_tile_shapes(up, down):
    """Explicit GB10 experiment for cyclic W3 jobs of up to 32 routes.

    Select one (kernel family, warps per block) tuple per direction before
    capture. Other layouts keep their usual launch. A graph retains its
    original configuration across later replays.
    """
    for pair in (up, down):
        if not (
            type(pair) is tuple
            and len(pair) == 2
            and type(pair[0]) is str
            and pair[0] in _TILE_KINDS
            and type(pair[1]) is int
            and pair[1] in (2, 4, 8, 16)
        ):
            raise ValueError("Select a W3 tile family and 2, 4, 8 or 16 warps")
    token = _W3_TILE.set((up, down))
    try:
        yield
    finally:
        _W3_TILE.reset(token)


@contextmanager
def w3_vectors(enabled=True):
    """Pack private W3 activations in the router and activation epilogues.

    Only for paired cyclic W3 experts at 2..16 decode positions. Enter
    before capture. This does not change the checkpoints or sorted plans.
    """
    if type(enabled) is not bool:
        raise ValueError("Use a boolean for vector W3 activations")
    token = _W3_VECTORS.set(enabled)
    try:
        yield
    finally:
        _W3_VECTORS.reset(token)


@contextmanager
def narrow_int8(enabled=True):
    """Enable exact BF16 operands on 1..8 INT8 attention rows during capture."""
    if type(enabled) is not bool:
        raise ValueError("Use a boolean for narrow INT8")
    token = _NARROW_INT8.set(enabled)
    try:
        yield
    finally:
        _NARROW_INT8.reset(token)


_W3_GATE = ContextVar("gb10_w3_gate", default=None)


@contextmanager
def _gated_experts(mode, *, warps=4):
    """Select an experimental full-live path inside the existing W3 vector scope."""
    if (
        type(mode) is not str
        or mode not in ("serial", "shared", "twin")
        or type(warps) is not int
        or warps not in (2, 4, 8)
    ):
        raise ValueError("Use serial, shared or twin W3 with 2, 4 or 8 warps")
    token = _W3_GATE.set((mode, warps))
    try:
        yield
    finally:
        _W3_GATE.reset(token)


@contextmanager
def narrow_experts(enabled=True):
    """During capture, pack W3 activations and columns for 2..8 positions."""
    if type(enabled) is not bool:
        raise ValueError("Use a boolean for narrow W3 experts")
    token = _W3_NARROW.set(enabled)
    try:
        yield
    finally:
        _W3_NARROW.reset(token)


@contextmanager
def _column_tiles(plan, *, reuse=False):
    if type(reuse) is not bool or (reuse and plan is None):
        raise ValueError("Expected column factors for two-pass W3")
    flag = _W3_REUSE.set(reuse)
    token = _W3_COLUMNS.set(plan)
    try:
        yield
    finally:
        _W3_COLUMNS.reset(token)
        _W3_REUSE.reset(flag)


@contextmanager
def w3_tile_vectors(enabled=True):
    """Transpose private W3 activations for 17..128 requests with tile=32.

    Choose before graph capture. At these widths this setting takes
    precedence over w3_tile_shapes. Checkpoint and prefill layouts stay
    unchanged. Live masks are supported through request 64.
    """
    if type(enabled) is not bool:
        raise ValueError("Use a boolean for tiled W3 activations")
    token = _W3_TILE_VECTORS.set(enabled)
    try:
        yield
    finally:
        _W3_TILE_VECTORS.reset(token)


@contextmanager
def w3_routes(enabled=True):
    """Select W3 launch shapes before constructing a fresh decoder or graph.

    Only touches Qwen4 cyclic W3 expert projections. Captured graphs retain
    their original dispatch when replayed outside this context.
    """
    if type(enabled) is not bool:
        raise ValueError("Use a boolean to select W3 launch shapes")
    token = _W3_ROUTES.set(enabled)
    try:
        yield
    finally:
        _W3_ROUTES.reset(token)


@contextmanager
def device_plan(enabled=True):
    """Scope device-resident job dispatch to a validated private prefill."""
    if type(enabled) is not bool:
        raise ValueError("Expected boolean prefill setting")
    token = _DEVICE_PLAN.set(enabled)
    try:
        yield
    finally:
        _DEVICE_PLAN.reset(token)


def prompt_routes():
    """Defer validation to the end of a fresh short staged prefill."""
    from .prompt_routes import enabled

    return enabled()


def _check_pending(pending):
    if not pending:
        return None
    result = torch.stack(pending).tolist()
    _hit("job_transfer")
    if any(s[6] < 0 for s in result):
        raise ValueError("Out-of-range expert index")
    return result


@contextmanager
def observe(*, prior=False, graph_only=False):
    """Record launches, optionally only those actually captured by CUDA.

    The classic and stream decoders both run synthetic prompts and warmup
    before recording their graphs. Those passes can take different routes.
    """
    hits = []
    saved = _WATCH.set((prior, hits, graph_only))
    try:
        yield hits
    finally:
        _WATCH.reset(saved)


def _hit(name):
    watch = _WATCH.get()
    if watch and (not watch[2] or torch.cuda.is_current_stream_capturing()):
        watch[1].append(name)


@contextmanager
def active(binding, ids, *, deferred=None):
    watch = _WATCH.get()
    allowed = (
        binding is not None
        and ids.ndim == 2
        and ids.size(0) == 1
        and 13 <= ids.size(1) <= 32768
        and not (watch and watch[0])
    )
    from . import checks, prompt_routes

    direct = allowed and ids.size(1) <= 2048 and prompt_routes._ACTIVE.get()
    staged_graph = direct and deferred is not None and checks._CAPTURING.get()
    if deferred is not None and not (
        type(deferred) is list
        and not deferred
        and allowed
        and (_DEVICE_PLAN.get() or staged_graph)
        and torch.cuda.is_current_stream_capturing()
    ):
        raise RuntimeError("Only a private graph can defer its prompt checks")
    if direct and (
        _DEVICE_PLAN.get()
        or _PROMPTS.get()
        or _ROW_CACHE.get() is not None
        or (torch.cuda.is_current_stream_capturing() and not staged_graph)
    ):
        raise RuntimeError("Direct prompt jobs require a fresh single-stream request")
    queue = [] if direct else None
    saved = prompt_routes._PENDING.set(queue)
    mark = _ACTIVE.set(binding if allowed else None)
    checks = [] if allowed and _DEVICE_PLAN.get() else None
    token = _PENDING.set(checks)
    prepared = residual_norm._READY.set(None)
    try:
        yield
        if deferred is None:
            _check_pending(queue if direct else checks)
        else:
            deferred.extend(queue if direct else checks)
    finally:
        residual_norm._READY.reset(prepared)
        _PENDING.reset(token)
        prompt_routes._PENDING.reset(saved)
        _ACTIVE.reset(mark)


def _launch(function, blocks, threads, *tensors, rows=1, control=None):
    # An optional by-value u64 follows the pointer arguments.
    from cuda.bindings import driver as cu

    values = [t.data_ptr() for t in tensors]
    if control is not None:
        values.append(control)
    args = (ctypes.c_uint64 * len(values))(*values)
    ptrs = (ctypes.c_void_p * len(args))(
        *(ctypes.addressof(args) + 8 * i for i in range(len(args)))
    )
    stream = cu.CUstream(torch.cuda.current_stream().cuda_stream)
    (status,) = cu.cuLaunchKernel(
        function, blocks, rows, 1, threads, 1, 1, 0, stream, ctypes.addressof(ptrs), 0
    )
    if status != cu.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"Rust prefill launch failed with {status!r}")


@cache
def _functions(context, index):
    from cuda.bindings import driver as cu

    def unwrap(result):
        status, value = result
        if status != cu.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"Rust prefill module failed with {status!r}")
        return value

    if not context or index != torch.cuda.current_device():
        raise RuntimeError("Use the current CUDA context")
    from . import (
        byteproj,
        dual,
        embeddings,
        exponent,
        gate_kv,
        int8_panel,
        mixed,
        narrow_int8,
        pairs,
        panel_fit,
        qkv,
        shared_down,
        signed,
        survivor,
        table_fit,
    )

    ptx = Path(__file__).with_name("device.ptx").read_bytes()
    module = unwrap(cu.cuModuleLoadData(ptx + b"\0"))
    functions = {
        name: unwrap(cu.cuModuleGetFunction(module, name.encode("ascii")))
        for name in (
            "fanout",
            "mix",
            "mid_up",
            "mid_down",
            "wide_up",
            "gather_jobs",
            "gather_vectors",
            "gather_many",
            "gather_live",
            "ring2",
            "ring3",
            "gather_tiles",
            "gather_tiles_live",
            "gather_tile_vectors",
            "gather_tile_vectors_live",
            "compact_tiles",
            "compact_wide",
            *(
                f"{order}_jobs_{n}"
                for order in ("rank", "expert", "broad")
                for n in (256, 512, 1024)
            ),
            *(f"prompt_routes_{n}" for n in (128, 512, 1024, 2048)),
            "preflight_bits",
            "linked_commit",
            "ple_project32",
            "ring_pair2",
            "ring_pair3",
            "ring_h16",
            "match_h16",
            "ps_up",
            "ps_down",
            "ps_restore",
            "ph_up",
            "ph_down",
            "pw_up",
            "pw_down",
            "delta_ab",
            "ple_grams",
            "ple_residual",
            "ple_independent_ids",
            "ple_independent_filter",
            "residual_norm",
            "residual_decode",
            "hc_tail_prepare",
            "hc_tail_exact",
            "hc_tail_i8",
            "ph_restore",
            "pw_restore",
            "w2_up",
            "w2_down",
            "w2_restore",
            "w3_up",
            "w3_down",
            "w3_restore",
            "w3_vectors_up",
            "w3_vectors_down",
            "w3_narrow_up",
            "w3_narrow_down",
            "prompt_gate",
            "prompt_rates",
            "prompt_decay",
            "prompt_decay_all",
            *(
                f"w3_{layout}_gate_{mode}"
                for layout in ("vectors", "narrow")
                for mode in ("serial", "shared", "twin")
            ),
            "w3_vector_tiles_up",
            "w3_vector_tiles_down",
            "w3_broad_tiles_up",
            "w3_broad_tiles_down",
            "w3_column_tiles_up",
            "w3_reuse_tiles_up",
            "w3_column_tiles_down",
            "lane_dictionary",
            "lane_assign",
            "walsh_assign",
            "sign_dictionary",
            "sign_assign",
            "sign_walsh_assign",
            "sign_pack",
            "radix84_pack",
            "radix84_up",
            "radix84_down",
            "radix84_batch_up",
            "radix84_batch_down",
            "radix84_token_up",
            "radix84_token_down",
            "radix84_vector_up",
            "radix84_vector_down",
            "stripe84_up",
            "stripe84_down",
            "stripe84_batch_up",
            "stripe84_batch_down",
            "stripe84_token_up",
            "stripe84_token_down",
            "stripe84_vector_up",
            "stripe84_vector_down",
            "dual84_up",
            "dual84_down",
            "dual84_batch_up",
            "dual84_batch_down",
            "dual84_token_up",
            "dual84_token_down",
            "dual84_vector_up",
            "dual84_vector_down",
            "quint84_pack",
            "quint84_up",
            "quint84_down",
            "quint84_batch_up",
            "quint84_batch_down",
            "quint84_token_up",
            "quint84_token_down",
            "quint84_digits_up",
            "quint84_digits_down",
            "quint84_mul_up",
            "quint84_mul_down",
            "quint84_pair16_up",
            "quint84_pair16_down",
            "quint84_pair8_up",
            "quint84_pair8_down",
            "quint84_pair16d_up",
            "quint84_pair16d_down",
            "quint84_pair8d_up",
            "quint84_pair8d_down",
            "quint84_warp_up",
            "quint84_warp_down",
            "dual84_warp_up",
            "dual84_warp_down",
            "quint84_vector_up",
            "quint84_vector_down",
            "sign128_23_up",
            "sign128_23_down",
            "sign128_23_token_up",
            "sign128_23_token_down",
            "sign128_23_batch_up",
            "sign128_23_batch_down",
            "sign128_23_stream_up",
            "sign128_23_stream_down",
            "sign128_23_vector_up",
            "sign128_23_vector_down",
            "sign128_31_fix320_up",
            "sign128_31_fix320_down",
            "sign128_31_fix320_token_up",
            "sign128_31_fix320_token_down",
            "sign128_31_fix2048_token_up",
            "sign128_31_fix2048_token_down",
            "sign128_31_fix320_batch_up",
            "sign128_31_fix320_batch_down",
            "sign128_31_fix2048_up",
            "sign128_31_fix2048_down",
            "sign128_31_fix2048_batch_up",
            "sign128_31_fix2048_batch_down",
            "sign128_31_up",
            "sign128_31_down",
            "sign128_31_token_up",
            "sign128_31_token_down",
            "sign128_31_batch_up",
            "sign128_31_batch_down",
            "sign128_31_stream_up",
            "sign128_31_stream_down",
            "sign128_31_vector_up",
            "sign128_31_vector_down",
            "sign128_32_up",
            "sign128_32_down",
            "sign128_32_batch_up",
            "sign128_32_batch_down",
            "walsh25_up",
            "walsh25_down",
            "walsh35_up",
            "walsh35_down",
            "walsh40_up",
            "walsh40_down",
            "walsh25_stream_up",
            "walsh25_stream_down",
            "walsh35_stream_up",
            "walsh35_stream_down",
            "walsh25_vector_up",
            "walsh25_vector_down",
            "walsh35_vector_up",
            "walsh35_vector_down",
            "walsh25_batch_up",
            "walsh25_batch_down",
            "walsh35_batch_up",
            "walsh35_batch_down",
            "walsh40_batch_up",
            "walsh40_batch_down",
            "lane_pack",
            "pair25_assign",
            "pair35_assign",
            "pair_pack",
            "pair25_up",
            "pair25_down",
            "pair25_batch_up",
            "pair25_batch_down",
            "pair35_up",
            "pair35_down",
            "pair35_batch_up",
            "pair35_batch_down",
            "pair40_up",
            "pair40_down",
            "pair40_batch_up",
            "pair40_batch_down",
            "lane25_up",
            "lane25_down",
            "lane35_up",
            "lane35_down",
            "lane40_up",
            "lane40_down",
            "lane_jobs",
            "lane25_stream_up",
            "lane25_stream_down",
            "lane35_stream_up",
            "lane35_stream_down",
            "lane25_vector_up",
            "lane25_vector_down",
            "lane35_vector_up",
            "lane35_vector_down",
            "lane25_batch_up",
            "lane25_batch_down",
            "lane35_batch_up",
            "lane35_batch_down",
            "lane40_batch_up",
            "lane40_batch_down",
            "p4_up",
            "prefix_dictionary",
            "prefix_encode",
            "prefix_tile2",
            "prefix_tile3",
            "prefix_tile4",
            "prefix2_up",
            "prefix2_down",
            "prefix3_up",
            "prefix3_down",
            "p4_down",
            "p4_encode",
            "p4_dictionary",
            "p4_lookup",
            "p4_restore",
            *(
                f"{fmt}_tiles_{part}"
                for fmt in ("w2", "w3", "w3_planar", "w3_roll", "w3_roll_fp32", "p4")
                for part in ("up", "down")
            ),
            *(
                f"recover{b}{flag}_{part}"
                for b in (2, 3)
                for flag in ("", "t", "e4", "h16")
                for part in ("up", "down")
            ),
            "screen16",
            "screen32",
            *(
                f"mixer_{kind}{op}{n}"
                for kind in ("", "i8_")
                for op in ("down", "up")
                for n in (8, 16)
            ),
            "mixer_down32",
            "mixer_down64",
            "mixer_down128",
            "mixer_up32",
            "mixer_up64",
            "mixer_i8_down32",
            "mixer_i8_down64",
            "mixer_i8_down128",
            "mixer_i8_up32",
            "mixer_i8_up64",
            *pairs.NAMES,
            *signed.NAMES,
            *narrow_int8.NAMES,
            *dual.NAMES,
            *byteproj.NAMES,
            *int8_panel.NAMES,
            *int8_panel.PAIRED,
            *int8_panel.MIXED,
            *int8_panel.QUAD,
            *mixed.NAMES,
            *panel_fit.NAMES,
            "residual_path7",
            "dflux_window8",
            "zmax_tile256",
            "zmax_row970",
            "vocab4_d32",
            "vocab4_d128",
            "vocab12_d32",
            "vocab12_d128",
            "vocab_prepared_d128",
            "vocab4_seed",
            "vocab4_score",
            "native_head2",
            "native_head4",
            "native_head8",
            *survivor.NAMES,
            *table_fit.NAMES,
            *embeddings.NAMES,
            "expert_stamps",
            "expert_equal",
            "expert_filter",
            "expert_rank_rows",
            "expert_remap",
            *_GROUP_WARPS,
            *_STAGED_WARPS,
            "prompt_heads",
            "prompt_heads_rows64",
            "prompt_heads_panels64",
            "prompt_mix32",
            "prompt_mix64",
            "w3_inverse",
            "w3_fused_one_up",
            *(f"w3_rows{n}_{side}" for n in (96, 128) for side in ("up", "down")),
            *(
                f"w3_fused_{size}_{side}"
                for size in ("short", "mid", "long")
                for side in ("up", "down")
            ),
            "w3_one_down",
            "bf12_pack",
            "bf12_literals",
            "bf12_compare",
            "zero_copy_grams",
            *exponent.NAMES,
            *qkv.NAMES,
            *gate_kv.NAMES,
            *shared_down.NAMES,
            "linked_gate",
            "linked_down",
        )
    }
    return module, functions


def _job_bound(slots):
    """Maximum occupied 32-route groups at fixed graph width.

    For E distinct experts and V live routes, the first E groups consume
    one route each. A new group for an expert needs 32 more routes. The
    bound increases with E and V, so use E=min(slots,256), V=slots.
    """
    if (
        type(slots) is not int
        or not (136 <= slots <= 1024 or slots in (2048, 4096, 8192))
        or slots % 8
    ):
        raise ValueError("Expected 17..128, 256, 512 or 1024 top-eight rows")
    used = min(slots, 256)
    return used + (slots - used) // 32


def _compact(binding, jobs):
    """Remove holes after gather_tiles, keeping the projection input order."""
    from . import refine

    n = jobs.size(0)
    bound = _job_bound(n)
    refine._tensor(jobs, (n, 33), torch.int32, jobs.device, 4)
    if n == bound:
        return jobs
    if not jobs.is_cuda or jobs.device.index != torch.cuda.current_device():
        raise ValueError("Expected a route table on the current CUDA device")
    _, functions, launch = binding
    packed = jobs.new_empty((bound, 33))
    name = "compact_tiles" if n <= 1024 else "compact_wide"
    _hit(name)
    launch(functions[name], 1, 1024, jobs, packed, control=n)
    return packed


def _tile_shape(jobs, slots):
    return jobs.shape == (slots, 33) or (
        slots > 256 and jobs.shape == (_job_bound(slots), 33)
    )


def _broad_shape(jobs, slots):
    # At most one partial tile per expert. Keep the ordinary tile ABI separate.
    return slots in (2048, 4096, 8192) and jobs.shape == (252 + slots // 64, 65)


def _packed_tiles(x, w, jobs, book, out, *, vectors=False):
    """Consume private route tables. Reuse a decoded panel across up to eight fragments."""
    from . import checks, parity, refine

    if not isinstance(out, torch.Tensor) or out.ndim != 2:
        raise ValueError("Expected 17..128 sets of eight packed routes and 256 experts")
    slots = out.size(0)
    broad = _broad_shape(jobs, slots)
    if (
        tuple(w.shape) not in checks.PROJECTIONS
        or not (broad or _tile_shape(jobs, slots))
        or slots % 8
        or not (
            17 * 8 <= slots <= 128 * 8
            or (
                slots in (2048, 4096, 8192)
                and vectors is True
                and (broad or jobs.shape == (_job_bound(slots), 33))
                and _W3_COLUMNS.get() is not None
            )
        )
    ):
        raise ValueError("Expected 17..128 sets of eight packed routes and 256 experts")
    _, m, k = w.shape
    dev = w.low.device
    refine._tensor(jobs, (jobs.size(0), 65 if broad else 33), torch.int32, dev, 4)
    if type(vectors) is not bool or (
        vectors
        and (
            w.bits != 3
            or getattr(w, "rust_w3", False) is not True
            or book is not w.bias
            or book.data_ptr() % 16
        )
    ):
        raise ValueError("Expected vector W3 tiles with an aligned book")
    refine._tensor(
        x,
        (slots // 8 if k == 2048 else slots, k),
        torch.bfloat16,
        dev,
        16 if vectors else 4,
    )
    refine._tensor(out, (slots, m), torch.bfloat16, dev, 2)
    if getattr(w, "microscale", False):
        # P4 uses the shared dictionary and no auxiliary weight pointers.
        fmt = "p4"
        aux = (w.low,) * 3
    else:
        fmt = "w3_planar" if w.bits == 3 and _W3_ROUTES.get() else f"w{w.bits}"
        aux = (w.low if w.bits == 2 else w.high, w.scale, w.column)
    warps = 4 if k == 2048 else 8
    selected = _W3_TILE.get()
    columns = _W3_COLUMNS.get()
    passes = 1
    if vectors and columns is not None:
        if w not in columns.columns:
            raise ValueError("Missing private W3 column factors")
        aux = (w.high, w.scale, columns.columns[w])
        fmt, warps = "w3_column", 4
        passes = 1 if k == 2048 else 2
        if broad:
            fmt, passes = "w3_broad", (2 if k == 2048 else 4)
        elif k == 2048 and _W3_REUSE.get():
            fmt, passes = "w3_reuse", 2
    elif vectors:
        fmt, warps = "w3_vector", 4
    elif selected is not None and fmt in ("w3", "w3_planar"):
        fmt, warps = selected[int(k != 2048)]
    name = fmt + ("_tiles_up" if k == 2048 else "_tiles_down")
    _hit(name)
    _launch(
        parity._functions(dev)[name],
        m // (16 * warps * passes),
        32 * warps,
        x,
        w.low,
        *aux,
        book,
        jobs,
        out,
        rows=jobs.size(0),
    )
    return out


def _gather(binding, labels, live=None, *, tile=8, activation=None):
    """Group duplicate routes in jobs with one, two or four MMA fragments.

    labels are produced by the private router. Widths above eight may have
    more than eight requests for the same expert. Longer verifiers
    only use 32-slot jobs and have no live mask.
    """
    if not (
        labels.ndim == 2
        and labels.size(1) == 8
        and (
            2 <= labels.size(0) <= 128
            or (labels.size(0) in (256, 512, 1024) and tile == 32 and live is None)
        )
        and labels.dtype == torch.int64
        and labels.is_cuda
        and labels.is_contiguous()
        and not labels.is_neg()
    ):
        raise ValueError("Expected 2..128 rows or 256/512/1024 unmasked 32-slot tiles")
    _, functions, launch = binding
    if (
        type(tile) is not int
        or tile not in (8, 32)
        or (tile == 32 and labels.size(0) <= 16)
    ):
        raise ValueError(
            "Use eight slots, or 32 with 17..128, 256, 512 or 1024 requests"
        )
    if live is not None and not (
        16 < labels.size(0) <= 64
        and live.shape == (1,)
        and live.dtype == torch.int64
        and live.device == labels.device
        and not live.is_neg()
    ):
        raise ValueError("Expected one 64-bit live mask for 17..64 requests")
    mapped = labels.new_empty((labels.numel(), tile + 1), dtype=torch.int32)
    if activation is not None:
        from . import refine

        if (
            tile == 8 and labels.size(0) > 16
        ) or labels.device.index != torch.cuda.current_device():
            raise ValueError(
                "Use 8 slots at 2..16 rows or 32 at 17..128, 256, 512 or 1024 rows"
            )
        refine._tensor(
            activation, (labels.size(0), 2048), torch.bfloat16, labels.device, 16
        )
        packed = torch.empty_like(activation)
        name = "gather_vectors" if tile == 8 else "gather_tile_vectors"
        args = (labels, mapped, activation, packed)
        if live is not None:
            name += "_live"
            args = (*args, live)
        _hit(name)
        launch(functions[name], labels.numel(), 32, *args)
        return mapped, packed
    if live is not None:
        name = "gather_tiles_live" if tile == 32 else "gather_live"
        launch(functions[name], labels.numel(), 32, labels, mapped, live)
    else:
        name = (
            "gather_jobs"
            if labels.size(0) <= 16
            else ("gather_tiles" if tile == 32 else "gather_many")
        )
        launch(functions[name], labels.numel(), 32, labels, mapped)
    return mapped


def _check_jobs(binding, device):
    # One expert is selected for all 16 requests, with another selected
    # for the last nine. The rest exercise tails and singleton groups.
    rows = [[255, 1 if t >= 7 else 2, *range(8 + 6 * t, 14 + 6 * t)] for t in range(16)]
    wide = [
        [255, 1 if t >= 7 else 2, *(8 + (6 * t + j) % 247 for j in range(6))]
        for t in range(61)
    ]
    # In the longer unmasked scan the last warp starts after slot 991.
    # Include an expert whose last job crosses the 64th request.
    large = [
        [255, int(i > 4), *(2 + (i * 6 + j) % 253 for j in range(6))]
        for i in range(128)
    ]
    return all(_matches_slots(binding, device, ids) for ids in (rows, wide, large))


def _check_live(binding, device):
    # Qualify the optional planner once, outside capture. Include slot
    # 63 in a job that crosses a hole at slot 62.
    rows = [[255, 0, 1, 2, 3, 4, 5, 6 + i] for i in range(64)]
    return _matches_slots(binding, device, rows, -0x5555555555555556)


def _check_linked_jobs(binding, device, width):
    if type(width) is not int or width not in (256, 512, 1024):
        raise ValueError("Expected an extended 256, 512 or 1024 row verification")
    # Saturate every spare job. Test both the first and last stripe.
    rows = [list(range(8 * j, 8 * j + 8)) for j in range(32)] + [
        list(range(8)) for _ in range(width - 32)
    ]
    return all(
        _matches_slots(binding, device, order, tile=32, compact=True)
        for order in (rows, rows[::-1])
    )


def _check_dense_jobs(binding, device, masked):
    # All 256 experts occur once. Repeating the first eight 96 more
    # times adds exactly 24 extra jobs and reaches the 280-job bound.
    rows = [list(range(8 * j, 8 * j + 8)) for j in range(32)] + [
        list(range(8)) for _ in range(96)
    ]
    return _matches_slots(binding, device, rows, tile=32, compact=True) and (
        not masked
        or _matches_slots(
            binding, device, rows[:64], -0x1111111111111112, tile=32, compact=True
        )
    )


def _check_tiles(binding, device, masked):
    # Include 17th, 32nd, 33rd and 128th occurrences and short mixed groups.
    rows = [
        [
            255,
            0,
            1 if i < 33 else 2,
            3 if i < 17 else 4,
            *(5 + (i * 4 + j) % 250 for j in range(4)),
        ]
        for i in range(128)
    ]
    return _matches_slots(binding, device, rows, tile=32) and (
        not masked
        or _matches_slots(binding, device, rows[:64], -0x1111111111111112, tile=32)
    )


def _matches_slots(binding, device, rows, mask=None, *, tile=8, compact=False):
    entries = {}
    flat = [e for row in rows for e in row]
    expected = [[-1] * (tile + 1) for _ in flat]
    for slot, expert in enumerate(flat):
        if mask is not None and not mask & (1 << (slot // 8)):
            continue
        group = entries.setdefault(expert, [])
        if len(group) == tile:
            group.clear()
        group.append(slot)
        job = expected[group[0]]
        job[0] = expert
        job[len(group)] = slot
    live = (
        None if mask is None else torch.tensor([mask], dtype=torch.long, device=device)
    )
    result = _gather(
        binding, torch.tensor(rows, dtype=torch.long, device=device), live, tile=tile
    )
    if compact:
        result = _compact(binding, result)
        if len(flat) > 256:
            expected = [x for x in expected if x[0] >= 0]
            expected += [
                [-1] * 33 for _ in range(_job_bound(len(flat)) - len(expected))
            ]
    return result.tolist() == expected


def _fanout(binding, x, index):
    # Each sorted row has 2,048 channels. A thread moves eight BF16s.
    _, functions, launch = binding
    y = x.new_empty((index.numel(), 2048))
    inv = index.new_empty((index.numel(),), dtype=torch.int32)
    launch(functions["fanout"], 2 * index.numel(), 128, x, index, y, inv)
    return y, inv


def _reduce(binding, y, gates, inverse):
    _, functions, launch = binding
    result = y.new_empty((y.size(0) // 8, 2048))
    launch(functions["mix"], result.size(0) * 2, 128, y, gates, inverse, result)
    return result


# Warps per CTA for the GB10 prefill paths. Keep the measured faster
# existing kernels for the remaining jobs, including W3 short groups.
_GROUP_WARPS = {
    "w3_one_up": 2,
    "w3_mid_up": 2,
    "w3_mid_down": 4,
    "w3_long_up": 4,
    "w3_long_down": 8,
    "p4_one_up": 2,
    "p4_short_up": 4,
    "p4_short_down": 4,
    "p4_mid_up": 4,
    "p4_mid_down": 4,
}
_STAGED_WARPS = {
    f"w3_staged_{size}_{side}": 8
    for size in ("short", "mid", "long")
    for side in ("up", "down")
}
_STAGED = ContextVar("gb10_staged_prefill", default=None)
_GATE_TABLE = ContextVar("gb10_w3_gate_table", default=None)
_EXP_GATE = ContextVar("gb10_exponent_gate", default=None)


_LONG_TILES = ContextVar("gb10_long_prompt_tiles", default=None)


@contextmanager
def _projection_rows(up, down):
    """Experiment on fresh long prompts only. Keep all other job formats intact."""
    from . import kernels

    tiles = kernels._RowTiles(up, down)
    if _LONG_TILES.get() is not None:
        raise ValueError("Nested expert row settings")
    if (
        _PROMPTS.get()
        or _PENDING.get() is not None
        or _DEVICE_PLAN.get()
        or _ROW_CACHE.get() is not None
        or not _GROUP_NATIVE.get()
    ):
        raise ValueError("Use a single fresh staged prompt")
    if not (
        _EXP_GATE.get() is not None
        or (_STAGED.get() is not None and _GATE_TABLE.get() is not None)
    ):
        raise ValueError("Enable fused BF16 or W3 before choosing token rows")
    if torch.cuda.is_current_stream_capturing():
        raise ValueError("Select tiled experts outside CUDA graph capture")
    token = _LONG_TILES.set(tiles)
    try:
        yield
    finally:
        _LONG_TILES.reset(token)


def _projection_plan(n):
    # Never change pre-existing graphs, grouped or device-only jobs.
    if n < 8192:
        return None
    tiles = _LONG_TILES.get()
    if (
        tiles is None
        or _DEVICE_PLAN.get()
        or _PROMPTS.get()
        or _PENDING.get() is not None
        or _ROW_CACHE.get() is not None
        or not _GROUP_NATIVE.get()
        or torch.cuda.is_current_stream_capturing()
    ):
        return None
    return tiles


@contextmanager
def _staged_prefill(plan, *, gate=None):
    """Keep these weights alive through all launches and graph replays."""
    if plan is not None:
        from .w3 import ColumnPlan

        if type(plan) is not ColumnPlan or not plan.owners or not plan.ready():
            raise ValueError("Provide a fresh private W3 column plan")
    if gate is not None:
        from . import refine

        if plan is None:
            raise ValueError("A fused W3 gate requires staged weights")
        dev = plan.owners[0][1].device
        refine._tensor(gate, (65536,), torch.bfloat16, dev, 2)
    token = _STAGED.set(plan)
    previous = _GATE_TABLE.set(gate)
    try:
        yield
    finally:
        _GATE_TABLE.reset(previous)
        _STAGED.reset(token)


_GROUP_NATIVE = ContextVar("gb10_packed_prefill", default=True)


@contextmanager
def w3_single_down(enabled=True):
    """Use the four-lane transpose for private, aligned W3 prefill jobs."""
    if type(enabled) is not bool:
        raise ValueError("Expected a boolean singleton setting")
    token = _W3_SINGLE_DOWN.set(enabled)
    try:
        yield
    finally:
        _W3_SINGLE_DOWN.reset(token)


@contextmanager
def packed_prefill(enabled):
    """Switch only the prefill projections for a matched in-process run."""
    if type(enabled) is not bool:
        raise ValueError("Use a boolean for native packed prefill")
    token = _GROUP_NATIVE.set(enabled)
    try:
        yield
    finally:
        _GROUP_NATIVE.reset(token)


def packed_dispatch(x, w, plan, y):
    """Return a launcher for a private sorted prefill, after the storage guard."""
    binding = _ACTIVE.get()
    if binding is None or not _GROUP_NATIVE.get() or w.shape[0] != 256:
        return None
    from . import kernels, microscale

    if getattr(w, "rust_w3", False) is True and w.bits == 3:
        prefix = "w3"
        operands = (w.low, w.high, w.scale, w.column, w.bias)
    elif type(w) is microscale.Expert and w.fragment_words:
        prefix = "p4"
        operands = (w.low,) * 4 + (microscale.tables(x.device)[1],)
    else:
        return None
    offsets, jobs, sizes, mid, long = plan
    _, m, k = w.shape
    if not (
        (m, k) in ((1024, 2048), (2048, 512))
        and x.shape == (sizes[6], k)
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and x.data_ptr() % 4 == 0
        and w.low.device == x.device
        and mid == 32
    ):
        raise ValueError("Use a private, aligned Qwen4 prefill")
    width = kernels._long_name(long, True)
    suffix = "up" if k == 2048 else "down"
    _, functions, launch = binding
    staged = _STAGED.get() if prefix == "w3" else None
    fast = None
    if staged is not None and x.data_ptr() % 16 == 0:
        column = staged.columns.get(w)
        if column is None:
            raise ValueError("Missing private W3 prefill factors")
        fast = (w.low, w.high, w.scale, column, w.bias)

    if type(long) is kernels._RowTiles and (
        k != 512 or fast is None or _GATE_TABLE.get() is None
    ):
        raise ValueError("Wide jobs require a fused and staged W3 down projection")

    def dispatch(number):
        size = ("one", "short", "mid", "mid", "long", "long")[number]
        key = f"{prefix}_{size}_{suffix}"
        args = operands
        warps = _GROUP_WARPS.get(key)
        if fast is not None and number:
            key = f"w3_staged_{size}_{suffix}"
            args = fast
            warps = _STAGED_WARPS[key]
            if suffix == "down" and _GATE_TABLE.get() is not None:
                key = (
                    f"w3_{width}_down"
                    if size == "long" and width != "long"
                    else f"w3_fused_{size}_down"
                )
        if key == "w3_one_down" and _W3_SINGLE_DOWN.get() and _PROMPTS.get():
            if (
                any(t.data_ptr() % 16 for t in (x, w.column, w.bias, w.low))
                or w.high.data_ptr() % 8
            ):
                return False
            warps = 4
        if warps is None:
            return False
        launch(
            functions[key],
            m // (16 * warps),
            32 * warps,
            x,
            *args,
            offsets,
            jobs[number],
            y,
            rows=sizes[number],
        )
        _hit(key)
        return True

    return dispatch


def group(number, x, w, plan, y):
    """Replace only selected grouped matrix products in the lossless layout."""
    binding = _ACTIVE.get()
    if binding is None or number not in (2, 3, 4):
        return False
    offsets, jobs, counts, short, long = plan
    if not (
        short == 32
        and long == 64
        and w.bits == 12
        and getattr(w, "fragment_words", False)
        and w.shape[1:] == ((2048, 512) if number == 3 else (1024, 2048))
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and x.data_ptr() % 4 == 0
    ):
        return False
    _, functions, launch = binding
    key = ("mid_up", "mid_down", "wide_up")[number - 2]
    warps = 2 if number == 4 else 4
    launch(
        functions[key],
        w.shape[1] // (16 * warps),
        warps * 32,
        x,
        w.low,
        w.high,
        w.tags,
        w.literals,
        offsets,
        jobs[number],
        y,
        rows=counts[number],
    )
    _hit(key)
    return True


def _padded_pair(up, down):
    """Only projections supporting unused (-1) device jobs and grouped rows."""
    from . import microscale, mixed, trellis
    from .exponent import Exponents

    if up.shape[0] != 256 or down.shape[0] != 256:
        return False
    if type(up) is type(down) is Exponents:
        return True

    def width(w):
        if getattr(w, "fragment_words", False) is not True:
            return None
        # Format 2052 enables the sentinel guard in the Triton fallback.
        # The CUDA Rust readers also return before reading a -1 expert.
        if type(w) in (microscale.Expert, mixed.Expert):
            return 4
        if type(w) is trellis.Expert:
            if w.bits == 3 and getattr(w, "rust_w3", False) is True:
                return 3
            if w.bits == 2 and getattr(w, "rust_w2", False) is True:
                return 2
        return None

    bits = {width(up), width(down)}
    return bits <= {2, 3} or bits <= {3, 4}


def _gate_up(binding, x, index, plan, w, silu, act, *, inverse=None):
    """Read token rows by their private sorted route order. Return sorted SiLU(gate)*up."""
    from transformers.activations import SiLUActivation

    from . import kernels, refine

    if not (
        type(act) in (SiLUActivation, torch.nn.SiLU)
        and not getattr(act, "inplace", False)
        and not act._forward_hooks
        and not act._forward_pre_hooks
        and "forward" not in vars(act)
    ):
        raise ValueError("Fused W3 requires the original pointwise SiLU")
    offsets, jobs, sizes, mid, long = plan
    n = len(x)
    dev = x.device
    columns = _STAGED.get()
    width = kernels._long_name(long)
    if (
        columns is None
        or w not in columns.columns
        or w.shape != (256, 1024, 2048)
        or w.low.device != dev
        or not 13 <= n <= 32768
        or sizes[6] != 8 * n
        or mid != 32
    ):
        raise ValueError("Expected a private W3 job table and matching prompt")
    refine._tensor(x, (n, 2048), torch.bfloat16, dev, 16)
    refine._tensor(index, (8 * n,), torch.int64, dev, 8)
    refine._tensor(silu, (65536,), torch.bfloat16, dev, 2)
    _, functions, launch = binding
    slots = 8 * n
    inv = inverse
    if inv is None:
        inv = index.new_empty((slots,), dtype=torch.int32)
        launch(
            functions["w3_inverse"],
            (slots + 127) // 128,
            128,
            index,
            inv,
            control=slots,
        )
        _hit("w3_inverse")
    else:
        refine._tensor(inv, (slots,), torch.int32, dev, 4)
        _hit("w3_prompt_inverse")
    y = x.new_empty((slots, 512))
    for j, size in ((0, "one"), (1, "short"), (2, "mid"), (4, "long")):
        if sizes[j]:
            name = (
                f"w3_{width}_up"
                if size == "long" and width != "long"
                else "w3_fused_" + size + "_up"
            )
            launch(
                functions[name],
                32 if j == 0 else 8,
                64 if j == 0 else 256,
                x,
                w.low,
                w.high,
                w.scale,
                w.column if j == 0 else columns.columns[w],
                w.bias,
                offsets,
                jobs[j],
                y,
                index,
                silu,
                rows=sizes[j],
            )
            _hit(name)
    return y, inv


def routed(x, ids, weights, up, down, act):
    """All tensors have already passed PackedExperts' shape and storage guards."""
    from . import kernels

    binding = _ACTIVE.get()
    prompts = _PROMPTS.get()
    if prompts and (binding is None or x.data_ptr() % 16 or x.size(0) > 2048):
        raise ValueError("Cannot preserve the grouped prompt reduction")
    if binding is None or x.data_ptr() % 16:
        return None
    silu = _EXP_GATE.get()
    if silu is not None:
        from . import exponent_stage

        return exponent_stage.routed(binding, x, ids, weights, up, down, act, silu)
    from . import prompt_routes

    direct = prompt_routes._PENDING.get() is not None
    inverse = None
    memo = _ROW_CACHE.get()
    long_prompt = x.size(0) > 8192 and memo is None
    columns = _STAGED.get() if long_prompt else None
    if long_prompt and (
        columns is None
        or not _GROUP_NATIVE.get()
        or _DEVICE_PLAN.get()
        or up not in columns.columns
        or down not in columns.columns
    ):
        # Always retain the original full grouped_mm policy outside
        # explicit W3 prompt staging, including fixed device queues.
        labels, idx = ids.flatten().sort()
        counts = torch.histc(labels.int(), bins=256, min=0, max=255)
        offsets = counts.cumsum(0, dtype=torch.int32)

        def apply(x, w):
            return torch.nn.functional.grouped_mm(
                x, kernels.unpack(w).transpose(1, 2), offs=offsets
            )
    else:
        pending = _PENDING.get()
        if direct:
            if not (
                _GATE_TABLE.get() is not None
                and _GROUP_NATIVE.get()
                and _padded_pair(up, down)
            ):
                raise RuntimeError(
                    "Direct W3 prompt jobs require fused padded projections"
                )
            idx, inverse, plan = prompt_routes.staged(binding, ids)
        elif prompts:
            from . import prefill_group

            if not _padded_pair(up, down):
                raise ValueError("Unsupported grouped prompt projections")
            idx, plan = prefill_group.schedule(ids, prompts)
            _hit("prompt_plan")
        elif pending is not None and _padded_pair(up, down):
            idx, plan = kernels._device_schedule(ids, pending)
            _hit("device_jobs")
        elif (
            (tiles := _projection_plan(x.size(0))) is not None
            and _GATE_TABLE.get() is not None
            and (packed := _STAGED.get()) is not None
            and up in packed.columns
            and down in packed.columns
        ):
            idx, plan = kernels._extended_schedule(ids, tiles=tiles)
            if long_prompt:
                _hit("extended_w3")
        elif long_prompt:
            # Full per-expert lengths and up to 512 long tiles per run.
            # Always validate labels before dereferencing the high tile.
            idx, plan = kernels._extended_schedule(ids)
            _hit("extended_w3")
        elif memo is not None:
            idx, plan = (
                kernels._extended_schedule(ids)
                if x.size(0) > 8192
                else kernels.schedule(ids, checked=True)
            )
            plan, complete, finish = memo.select(
                binding, x, ids, weights, up, down, act, idx, plan
            )
            if complete:
                _hit("reused_layer")
                return finish(None)
        else:
            idx, plan = kernels.schedule(ids)

        def apply(x, w):
            if memo is not None:
                if memo.compact and memo.n > 8192:
                    # No sparse evaluation was requested for this layer.
                    # Preserve the ordinary full long-prompt policy.
                    return torch.nn.functional.grouped_mm(
                        x, kernels.unpack(w).transpose(1, 2), offs=plan[0]
                    )
                if memo.bank and not memo.compact:
                    return kernels.grouped(x, w, plan, clear=True)
            return kernels.grouped(x, w, plan)

    gate = _GATE_TABLE.get()
    if (
        gate is not None
        and memo is None
        and not _DEVICE_PLAN.get()
        and _GROUP_NATIVE.get()
        and _PENDING.get() is None
    ):
        activated, inverse = _gate_up(
            binding, x, idx, plan, up, gate, act, inverse=inverse
        )
    else:
        sorted_inputs, inverse = _fanout(binding, x, idx)
        z = apply(sorted_inputs, up)
        del sorted_inputs
        a, b = z.chunk(2, dim=-1)
        activated = act(a) * b
        del a, b, z
    outputs = apply(activated, down)
    _hit("routed")
    y = _reduce(binding, outputs, weights, inverse)
    return finish(y) if memo is not None else y


def _inject(x, y, f, following=None):
    from . import small

    if (
        x.is_contiguous()
        and y.is_contiguous()
        and f.is_contiguous()
        and x.dtype == y.dtype == f.dtype == torch.bfloat16
        and x.shape[-1] == 8192
        and y.shape == (*x.shape[:-1], 2048)
        and f.shape == (*x.shape[:-1], 4)
    ):
        _hit("residual")
        if following is not None:
            result = residual_norm.prepare(_ACTIVE.get(), following, x, y, f)
            if result is not None:
                return result
        return small.join(x, y, f)
    return x + (y.unsqueeze(-2) * f.unsqueeze(-1)).flatten(-2)


def _layer(
    original,
    norms,
    hidden_states,
    position_embeddings,
    attention_mask=None,
    conv_mask=None,
    cache=None,
    ple_input_ids=None,
    **kwargs,
):
    # This is a temporary adapter on validated private decoder layers only.
    # Retain calls through the public child modules (including the MTP taps).
    if _ACTIVE.get() is None:
        return original(
            hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            conv_mask=conv_mask,
            cache=cache,
            ple_input_ids=ple_input_ids,
            **kwargs,
        )
    layer = original.__self__
    x = hidden_states
    if layer.ple is not None:
        x = x + layer.ple(x, ple_input_ids, cache, conv_mask=conv_mask, **kwargs)
    hidden, skip, weight = layer.attn_hyper_connection(x)
    if layer.layer_type == "linear_attention":
        update = layer.linear_attn(
            hidden, cache=cache, attention_mask=conv_mask, **kwargs
        )
    else:
        update, _ = layer.self_attn(
            hidden_states=hidden,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            cache=cache,
            **kwargs,
        )
    x = _inject(skip, update, weight, norms[0])
    del hidden_states, skip, hidden, update
    hidden, skip, weight = layer.mlp_hyper_connection(x)
    return _inject(skip, layer.mlp(hidden), weight, norms[1])


@cache
@torch.inference_mode()
def _qualified(context, device):
    """Use only a local generator and small synthetic layers, once per context."""
    from transformers.integrations.moe import _unsort

    from . import kernels, loss_frag, lossless

    binding = (*_functions(context, device.index), _launch)
    if not _check_jobs(binding, device):
        return None
    generator = torch.Generator(device=device).manual_seed(741)

    def values(*shape):
        return torch.randn(
            *shape, device=device, dtype=torch.bfloat16, generator=generator
        )

    def equal(a, b):
        return torch.equal(a.view(torch.int16), b.view(torch.int16))

    from . import pairs

    if not pairs.check(binding, values):
        return None
    for n in (13, 127, 847):
        x = values(n, 2048)
        gates = values(n, 8)
        y = values(8 * n, 2048)
        y[::19] *= 2**32
        p = torch.randperm(n * 8, generator=generator, device=device)
        sorted_x, inverse = _fanout(binding, x, p)
        wanted = (_unsort(y, p).view(n, 8, 2048) * gates.unsqueeze(-1)).sum(1)
        if not equal(sorted_x, x[p // 8]) or not equal(
            _reduce(binding, y, gates, inverse), wanted
        ):
            return None
    counts = (1, 1, 17, 19, 20, 21, 22, 31, 32, 33, 47, 64, 65, 79, 80, 81, 117, 255)
    ids = torch.repeat_interleave(
        torch.arange(len(counts), device=device), torch.tensor(counts, device=device)
    )
    _, plan = kernels.schedule(ids)
    with observe(), active(binding, ids.view(1, -1)):
        for m, k in ((1024, 2048), (2048, 512)):
            w = values(len(counts), m, k)
            x = values(ids.numel(), k)
            # One subnormal tie in each direction. In 2**-149 units,
            # 1, 1/2, -1, 32768 yield 32769 with a fused update, 32768
            # if each product is rounded before the accumulation.
            loc = [j * (16 if k == 2048 else 1) for j in range(4)]
            w[:2, :, loc] = w.new_tensor([2**-16, 2**-17, 2**-16, 0.5])
            x[:2].zero_()
            x[:2, loc] = x.new_tensor([2**-133, 2**-133, -(2**-133), 2**-133])
            x[1].neg_()
            obj = lossless.encode(w)
            loss_frag.transform(obj)
            z = kernels.grouped(x, obj, plan)
            ref = torch.nn.functional.grouped_mm(
                x, w.transpose(1, 2), offs=plan[0][: len(counts)]
            )
            if (
                not equal(z, ref)
                or not bool((z[0].view(torch.int16) == 1).all())
                or not bool((z[1].view(torch.int16) == -32767).all())
            ):
                return None
    return binding


def qualify(device):
    try:
        from cuda.bindings import driver as cu
    except ImportError:
        return None
    if torch.cuda.is_current_stream_capturing():
        return None
    from .checks import supported

    if not supported(device):
        return None
    status, context = cu.cuCtxGetCurrent()
    if status == cu.CUresult.CUDA_SUCCESS and not int(context):
        # A device query alone can leave the caller thread without a
        # current context. Initialize through PyTorch before loading PTX.
        torch.zeros(1, device=device)
        status, context = cu.cuCtxGetCurrent()
    if status != cu.CUresult.CUDA_SUCCESS or not int(context):
        return None
    return _qualified(int(context), device)


def install(model, attention, stack):
    binding = qualify(model.model.language_model.embed_tokens.weight.device)
    if binding is not None:
        text = model.model.language_model
        plans = residual_norm.install(text, attention, stack)
        for layer in text.layers:
            norms = plans.get(layer, (None, None))
            stack.enter_context(attention.integration._replace(layer, _layer, norms))
    return binding
