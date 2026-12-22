"""Greedy text generation from a pinned local Qwen4 checkpoint."""

import argparse
import itertools
import json
import sys
from contextlib import ExitStack, contextmanager, nullcontext
from pathlib import Path
from time import perf_counter, perf_counter_ns

import kernels
import torch
from transformers import AutoTokenizer

import gb10_memory
import prefix_session
from plans import MIXED, PARTIAL, UNIFORM, WIDE, layout

HERE = Path(__file__).resolve().parent
DEFAULT_RECORDS = HERE.parents[1] / "reports/qwen4-gb10/gb10-01/lowbit"


def package(name):
    return kernels.get_local_kernel(HERE.parent / name / "build")


def parse_prompt_ids(text, capacity):
    """Read a comma-separated sequence already formatted for this checkpoint."""
    fields = text.split(",")
    if len(fields) > capacity:
        raise ValueError(f"More than {capacity} prompt IDs")
    result = []
    for token in fields:
        word = token.strip()
        if (
            not 1 <= len(word) <= 6
            or not word.isascii()
            or not word.isdecimal()
            or int(word) >= 248320
        ):
            raise ValueError("Use comma-separated token IDs in 0..248319")
        result.append(int(word))
    return result


def encode(tok, text, thinking=False):
    ids = tok.apply_chat_template(
        [{"role": "user", "content": text}],
        enable_thinking=thinking,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )["input_ids"]
    return ids.contiguous().cuda()


TRELLIS_FIT = frozenset(
    (*WIDE, "signed-fit3", "signed-small", "cyclic-fit3", "ring-fit3")
)


def _trellis_build(api, args, options):
    """Accelerate only the original W2/W3 loading pass, never decoding."""
    widths = [b for pair in options["bits"] for b in pair]
    ple = options["ple_bits"]
    if not (
        options.get("trellis") is True
        and options["group"] == 128
        and len(widths) == 80
        and set(widths) <= {2, 3}
        and ple in (2, 3)
    ):
        raise ValueError("Expected 80 trellis projections and group-128 PLE")
    with (
        api.rust_viterbi() as paths,
        api.rust_panel_fit() as panels,
        api.rust_ple_fit() as tables,
    ):
        model = api.load_quantized(args.root, **options)
    # A device may already be qualified. Each fresh qualification adds
    # two projections, each with four batches and two unsigned scale fits.
    signed = options.get("signed_scales", False)
    mode = "cyc" if options.get("cyclic") else "exp"
    for bits in set(widths):
        batches = widths.count(bits) * 32
        n = paths.get(f"survivor_{mode}{bits}", 0)
        expected = batches * (8 if signed else 2)
        if (
            n not in (expected, expected + 16)
            or panels.get(f"panel_fit{bits}") != n
            or panels.get(f"panel_rank{bits}", 0) != batches * (4 if signed else 0)
        ):
            raise RuntimeError("Incomplete CUDA Rust expert search or fit")
    prefix = "trellis2" if ple == 2 else "trellis"
    # 128 equal shards, five chunks each. Each sign tries two symbol paths.
    count = 128 * 5
    positive = tables.get(prefix + "_pos", 0)
    negative = tables.get(prefix + "_neg", 0)
    # A new table checks both signs once. W3 also compares against
    # the old signed fitter, which uses four extra searches.
    qualification = positive - count
    if (
        qualification not in (0, 1)
        or negative != count * int(signed) + qualification
        or tables.get(prefix + "_first") != positive + negative
        or paths.get(f"survivor_ple{ple}", 0)
        != 2 * (positive + negative) + 4 * qualification * int(ple == 3)
    ):
        raise RuntimeError("Incomplete CUDA Rust PLE search or fit")
    args.trellis_fit_calls = {**paths, **panels, **tables}
    return model


SIGNS = ("sign31", "walsh84")


def _signed_request(args):
    if (
        args.engine == "classic"
        or args.batch_size != 1
        or args.double_suffix
        or args.staged_prefill
        or args.rust_mixed_decode
        or args.rust_w3
        or args.rust_h16
        or args.rust_cyclic
    ):
        raise ValueError(
            "Signed tables need one stream, their own expert kernels and at most 16 verification positions"
        )


def prepare(api, a):
    trellis_fit = getattr(a, "rust_trellis_fit", False)
    if type(trellis_fit) is not bool or (
        trellis_fit and (a.cached or a.profile not in TRELLIS_FIT)
    ):
        raise ValueError(
            "Use --rust-trellis-fit only when converting a group-128 W2/W3 trellis profile"
        )
    expert_fit = getattr(a, "rust_expert_fit", False)
    if type(expert_fit) is not bool or (
        expert_fit and (a.cached or a.profile not in ("expert4", "expert35"))
    ):
        raise ValueError("Use --rust-expert-fit only when building expert4 or expert35")
    rust_pack = getattr(a, "rust_pack", False)
    direct_read = getattr(a, "direct_read", None)
    mapped = getattr(a, "mapped_grams", False)
    from_file = getattr(a, "mapped_pack", False)
    touch = getattr(a, "expert_pages", None)
    pinned = getattr(a, "pinned_experts", False)
    if type(pinned) is not bool or (pinned and not from_file):
        raise ValueError("--pinned-experts requires --mapped-pack")
    if touch is not None and not from_file:
        raise ValueError("--expert-pages requires --mapped-pack")
    if rust_pack or direct_read is not None or mapped or from_file:
        if a.cached or a.profile != "lossless-plus":
            raise ValueError(
                "Lossless import options require the lossless-plus profile"
            )
        return api.load_lossless(
            a.root,
            dense="extended",
            rust_pack=rust_pack or from_file,
            direct_read=direct_read,
            **({"mapped_pack": True} if from_file else {}),
            **({"pinned_experts": True} if pinned else {}),
            **({"expert_pages": touch} if touch is not None else {}),
            **({"mapped_grams": True} if mapped else {}),
        )
    if a.cached:
        return api.load_cache(a.root, a.cached)
    if a.profile == "lossless-plus":
        return api.load_lossless(a.root, dense="extended")
    if a.profile in SIGNS:
        _signed_request(a)
        model = api.load_signed(a.root, a.profile)
    elif a.profile in ("expert4", "expert35"):
        if getattr(a, "engine", None) == "classic":
            raise ValueError("Per-expert W3/P4 requires stream decoding")
        import expert_widths

        weights = json.loads((a.records.parent / "channel4/weights.json").read_text())
        plan = expert_widths.plans(weights)["plans"][a.profile]
        if expert_fit:
            with api.rust_viterbi() as search, api.rust_panel_fit() as scales:
                model = api.load_expert_widths(a.root, plan["mask"])
            # The two profiles both have W3 experts and signed scale selection.
            # Never label a missing launcher or silent fallback a Rust conversion.
            n = search.get("survivor_cyc3", 0)
            # Unsigned preflight panels also use the fitter but never rank.
            batches = sum(
                (256 - count + 7) // 8 for count in plan["stats"]["p4_counts"]
            )
            if n < batches * 8 or scales != {
                "panel_fit3": n,
                "panel_rank3": batches * 4,
            }:
                raise RuntimeError("Incomplete CUDA Rust expert fit")
            a.expert_fit_calls = {**search, **scales}
        else:
            model = api.load_expert_widths(a.root, plan["mask"])
    elif a.profile in ("spectral4", "variance4"):
        import spectral_profiles

        record = json.loads((a.records.parent / "spectral/weights.json").read_text())
        model = api.load_microscale(
            a.root, bits=spectral_profiles.layout(record, a.profile)
        )
    elif a.profile in ("blend4", "spread4", "channel4"):
        import blend_plan

        panel = "channel4" if a.profile == "channel4" else "blend4"
        data = json.loads((a.records.parent / panel / "weights.json").read_text())
        mask = data["plans"][a.profile]["mask"]
        if blend_plan.footprint(mask)["resident_bytes"] > blend_plan.LIMIT:
            raise ValueError("Expected a plan within the four-bit weight budget")
        model = api.load_microscale(a.root, bits=blend_plan.widths(mask))
    elif a.profile == "microscale":
        model = api.load_microscale(a.root)
    else:
        options, _ = layout(a.profile, a.records)
        model = (
            _trellis_build(api, a, options)
            if trellis_fit
            else api.load_quantized(a.root, **options)
        )
    if a.save_cache:
        api.save_cache(model, a.save_cache)
    return model


class Timer:
    def __init__(self):
        self.times = []

    def put(self, tokens):
        self.times.append(perf_counter())

    def end(self):
        pass


def residual_plan(model):
    """Inspect the loaded file too, including user caches with no profile."""
    if not isinstance(model, torch.nn.Module):
        return None
    coded = [w for w in model.modules() if hasattr(w, "scheme")]
    if not coded:
        return None
    mask = getattr(model, "_gb10_h16_mask", None)
    expected = 80
    if mask is not None:
        if (
            type(mask) is not tuple
            or len(mask) != 40
            or any(type(m) is not int or not 0 <= m < 4 for m in mask)
            or sum(mask) in (0, 120)
        ):
            raise ValueError("Invalid partial H16 cache")
        expected = sum(m.bit_count() for m in mask)
    if len(coded) == expected and all(w.scheme == "h16" and w.bits == 3 for w in coded):
        return "h16"
    return "classic"


def _mtp_thresholds(args):
    choice = getattr(args, "mtp_thresholds", None)
    if choice is None:
        return None
    if not (
        args.mtp == "wide"
        and not args.dflash
        and type(choice) in (tuple, list)
        and len(choice) == 2
        and all(type(n) in (int, float) for n in choice)
        and 0 <= choice[0] <= choice[1] <= 1
    ):
        raise ValueError(
            "--mtp-thresholds requires adaptive MTP7 and 0 <= keep <= extend <= 1"
        )
    return tuple(map(float, choice))


def options(api, model, args, *, loader=None):
    if loader is None:
        loader = package
    capable = getattr(model, "_gb10_dense", None) in ("extended", *api.dense.INT8_MODES)
    scheme = residual_plan(model)
    use_table = getattr(args, "h16_table", False)
    use_shared = getattr(args, "h16_shared", False)
    if use_shared and use_table:
        raise ValueError("Use only one H16 dictionary method")
    use_h16 = getattr(args, "rust_h16", False) or use_table or use_shared
    if use_h16 and scheme != "h16":
        raise ValueError(
            "--rust-h16 requires a W3 H16 model or a validated partial cache"
        )
    if scheme == "classic":
        if args.engine == "stream":
            raise ValueError("Use --engine classic for E4 or W2 parity weights")
        capable = False
    accelerated = capable if args.engine == "auto" else args.engine == "stream"
    if getattr(args, "prompt_mixer", False) and not accelerated:
        raise ValueError("--prompt-mixer requires the stream engine")
    if getattr(args, "rust_mixed_decode", False) and (
        not accelerated
        or not hasattr(model, "_gb10_expert_mask")
        or getattr(args, "batch_size", 1) != 1
    ):
        raise ValueError("--rust-mixed-decode requires a per-expert W3/P4 stream")
    if not accelerated and hasattr(model, "_gb10_expert_mask"):
        raise ValueError("Per-expert W3/P4 requires stream decoding")
    if accelerated and not capable:
        raise ValueError("The stream engine requires all 273 projections to be packed")
    if getattr(args, "rust_striped_k", False) and (
        not accelerated or args.capacity <= 2048 or getattr(args, "batch_size", 1) != 1
    ):
        raise ValueError("Striped K needs one stream with capacity above 2048")
    use_w3 = getattr(args, "rust_w3", False)
    use_cyclic = getattr(args, "rust_cyclic", False)
    if use_cyclic and (use_w3 or scheme == "h16" or not accelerated):
        raise ValueError("Rust W2/W3 requires bare cyclic experts and stream decoding")
    if use_w3 and not accelerated:
        raise ValueError("Rust W3 requires the stream engine")
    if getattr(args, "prefill_graph", []) and (
        not accelerated
        or getattr(args, "batch_size", 1) != 1
        or any(
            type(n) is not int or not 13 <= n <= min(2048, args.capacity)
            for n in args.prefill_graph
        )
    ):
        raise ValueError(
            "Prefill graphs require one accelerated request and sizes between 13 and 2048 within capacity"
        )
    if getattr(args, "short_residual", None) and (
        not accelerated
        or getattr(args, "batch_size", 1) != 1
        or getattr(args, "rust_short_mixer", False)
    ):
        raise ValueError("Short residuals need one stream without --rust-short-mixer")
    if getattr(args, "rust_short_mixer", False) and (
        not accelerated or getattr(args, "batch_size", 1) != 1
    ):
        raise ValueError("Rust short mixer needs a single accelerated request")
    if getattr(args, "rust_dual_attn", False) and not getattr(args, "rust_int8", False):
        raise ValueError("--rust-dual-attn requires --rust-int8 or --rust-int8-mtp7")
    if getattr(args, "rust_byte_attn", False) and getattr(args, "rust_int8", False):
        raise ValueError("Select only one Rust INT8 attention layout")
    if (
        getattr(args, "rust_int8", False) or getattr(args, "rust_byte_attn", False)
    ) and (
        not accelerated
        or getattr(args, "batch_size", 1) != 1
        or getattr(args, "profile", None) == "lossless-plus"
    ):
        raise ValueError(
            "Rust INT8 attention requires one stream with signed-byte dense projections"
        )
    if getattr(args, "fused_delta_prepare", False) and (
        not accelerated or getattr(args, "batch_size", 1) != 1
    ):
        raise ValueError(
            "Fused DeltaNet preparation needs a single accelerated request"
        )
    if getattr(args, "sparse_values", False) and not getattr(
        args, "pipelined_qsa", False
    ):
        raise ValueError("--sparse-values requires --pipelined-qsa")
    if getattr(args, "pipelined_qsa", False) and (
        not accelerated or getattr(args, "batch_size", 1) != 1
    ):
        raise ValueError("Pipelined QSA needs a single accelerated request")
    if getattr(args, "fused_residual", False) and (
        not accelerated or getattr(args, "batch_size", 1) != 1
    ):
        raise ValueError("Fused residuals need a single accelerated request")
    if getattr(args, "rust_window", False) and (
        not accelerated
        or getattr(args, "batch_size", 1) != 1
        or not (args.mtp or args.dflash)
    ):
        raise ValueError("Rust window needs single-stream draft verification")
    if getattr(args, "rust_scan", False) and (
        not accelerated or getattr(args, "batch_size", 1) != 1
    ):
        raise ValueError("Rust scan needs a single accelerated request")
    if getattr(args, "rust_delta", False) and not accelerated:
        raise ValueError("Rust DeltaNet requires the stream engine")
    if getattr(args, "rust_ple", False) and (
        not accelerated or getattr(args, "batch_size", 1) != 1
    ):
        raise ValueError("Rust PLE needs a single accelerated request")
    if not accelerated and getattr(args, "retain_prefill", False):
        raise ValueError("Keeping expanded dense weights requires the stream engine")
    if not accelerated and (args.mtp or args.dflash):
        raise ValueError("Drafts require the stream engine and 273 packed projections")
    if not accelerated and getattr(args, "batch_size", 1) > 1:
        raise ValueError(
            "Grouping requires the stream engine and 273 packed projections"
        )
    rust = getattr(args, "rust_draft", False)
    bits = getattr(args, "dflash_bits", None)
    if rust and not (args.mtp or args.dflash):
        raise ValueError("CUDA Rust binary proposals require MTP or DFlash2")
    if bits is not None and (
        not args.dflash or args.mtp or type(bits) is not int or bits not in (4, 8)
    ):
        raise ValueError("Packed proposal layers require DFlash2 and 4 or 8 bits")
    thresholds = _mtp_thresholds(args)
    rust_shortlist = getattr(args, "rust_shortlist", False)
    if type(rust_shortlist) is not bool or (
        rust_shortlist
        and not (args.mtp in ("auto", "wide") and rust and not args.dflash)
    ):
        raise ValueError("Use the Rust shortlist only with adaptive binary MTP")
    ko_prefix = getattr(args, "draft_ko_prefix", None)
    if ko_prefix is not None and not (
        type(ko_prefix) is int
        and ko_prefix in (8192, 16384, 32768, 65536)
        and rust
        and (
            (args.mtp in ("auto", "wide") and not args.dflash)
            or (getattr(args, "dflux", None) and not args.mtp)
        )
    ):
        raise ValueError("Use the vocabulary prefix with adaptive binary MTP or DFlux")
    tiers = getattr(args, "draft_tiers", False)
    if type(tiers) is not bool or (
        tiers and not (args.mtp == "wide" and rust_shortlist and ko_prefix == 65536)
    ):
        raise ValueError(
            "Draft tiers need MTP7, --rust-shortlist and --draft-ko-prefix 65536"
        )
    mtp_bits = getattr(args, "mtp_bits", None)
    if mtp_bits is not None and not (
        rust
        and args.mtp
        and not args.dflash
        and isinstance(mtp_bits, (tuple, list))
        and len(mtp_bits) == 2
        and all(type(v) is int and v in (4, 8) for v in mtp_bits)
    ):
        raise ValueError("Packed MTP requires a Rust draft and two widths of 4 or 8")
    lossless = {
        key: True
        for key in (
            "rust_experts",
            "rust_paired_experts",
            "rust_vector_experts",
            "rust_qkv",
            "rust_attn_proj",
            "rust_vector_attn",
        )
        if getattr(args, key, False)
    }
    if lossless and (not accelerated or args.profile != "lossless-plus"):
        raise ValueError("Rust projections require the lossless-plus stream decoder")
    if accelerated:
        extra = {"rust_w3": True} if use_w3 else {}
        if use_cyclic:
            extra["rust_cyclic"] = True
        if scheme == "h16":
            api.prepare_(
                model,
                rust_h16=True,
                **extra,
                **({"h16_table": True} if use_table else {}),
                **({"h16_shared": True} if use_shared else {}),
            )
        else:
            api.prepare_(model, **lossless, **extra)
    else:
        api.interleave_(model)
        if use_h16:
            api.interleave_h16_(
                model,
                **({"table": True} if use_table else {}),
                **({"shared": True} if use_shared else {}),
            )
    draft = None
    module = loader("gb10-binary-draft") if rust or bits is not None else None
    proposal = {"binary": module} if rust else {}
    if thresholds is not None:
        proposal["thresholds"] = thresholds
    if rust_shortlist:
        proposal["rust_shortlist"] = True
    if ko_prefix is not None:
        proposal["ko_prefix"] = ko_prefix
    if tiers:
        proposal["tiered"] = True
    if mtp_bits is not None:
        proposal["projection_bits"] = tuple(mtp_bits)
    if getattr(args, "wide_suffix", False):
        proposal["wide_suffix"] = True
        if getattr(args, "rust_screen", False):
            proposal["rust_screen"] = True
        if getattr(args, "double_suffix", False):
            proposal["double_suffix"] = True
            if getattr(args, "expert_tile", 8) == 32:
                proposal["expert_tile"] = 32
            if getattr(args, "attn_tile", 16) == 32:
                proposal["attn_tile"] = 32
            if getattr(args, "rust_mixer", False):
                proposal["rust_mixer"] = True
        if getattr(args, "quad_suffix", False):
            proposal["quad_suffix"] = True
        if getattr(args, "suffix_127", False):
            proposal["octet_suffix"] = True
            if getattr(args, "cycle_width", 128) >= 256:
                proposal["cycle_width"] = args.cycle_width
            if getattr(args, "compact_draft_graphs", False):
                proposal["compact_graphs"] = True
    if args.mtp in ("auto", "wide"):
        depth = 7 if args.mtp == "wide" else 5
        draft = api.load_mtp(args.root, depth=depth, adaptive=True, **proposal)
    elif args.mtp:
        draft = api.load_mtp(args.root, depth=args.mtp, **proposal)
    elif getattr(args, "dflux", None):
        if not (
            rust
            and args.dflash == args.dflux
            and args.capacity == 2048
            and args.adaptive
            and args.dflash_depth in (None, 7)
        ):
            raise ValueError(
                "Use the single-stream adaptive DFlux preset with 2048 positions"
            )
        flux = {}
        if getattr(args, "dflux_compact_kv", False):
            flux["compact_kv"] = True
        if getattr(args, "dflux_shared_graph", False):
            flux["shared_graph"] = True
        if getattr(args, "dflux_cost", None) is not None:
            flux["cost"] = args.dflux_cost
        if ko_prefix is not None:
            flux["ko_prefix"] = ko_prefix
        draft = api.load_dflux(
            args.root, args.dflux, rust=module, block_bits=bits, **flux
        )
    elif args.dflash:
        extra = (
            {"rust": module, "block_bits": bits, "binary": rust}
            if module is not None
            else {}
        )
        draft = api.load_dflash(
            args.root,
            args.dflash,
            depth=args.dflash_depth or 7,
            adaptive=args.adaptive,
            **extra,
        )
    if args.capacity > 2048 and not accelerated:
        raise ValueError(
            "Long prefixes require --engine stream with 273 packed projections"
        )
    return {"accelerated": accelerated, "draft": draft, "capacity": args.capacity}


def _suffix_capacity(n):
    return type(n) is int and n in (2048, 4096, 8192, 16384, 32768)


def _packed_request(args):
    # An unlabelled cache may hold microscaled weights. The driver checks
    # the concrete class and shape of all 80 projections after loading.
    return bool(
        getattr(args, "rust_w3", False)
        or getattr(args, "rust_cyclic", False)
        or getattr(args, "profile", None)
        in (
            "microscale",
            "blend4",
            "spread4",
            "channel4",
            "expert4",
            "expert35",
            "spectral4",
            "variance4",
            *SIGNS,
        )
        or getattr(args, "cached", None)
    )


W3_QUEUE32 = ("base", "planar", "paired", "both")
STATE_POLICIES = {
    f"p{period}w{warps}": (period, warps)
    for period in (1, 2, 3, 4)
    for warps in (4, 8, 16)
} | {f"p{period}w16": (period, 16) for period in (6, 8, 12, 16)}


def bf16_preset(args):
    """The full-score, synchronous 128-way path. Never turn on a draft or screening."""
    if (
        args.profile not in (None, "lossless-plus")
        or args.cached is not None
        or args.engine == "classic"
        or args.batch_size not in (None, 128)
        or args.prefill_group not in (None, getattr(args, "bf16_join", None) or 8)
        or args.capacity not in (None, 2048)
        or args.expert_tile not in (None, 32)
        or args.attn_tile not in (None, 32)
        or args.screen_bits is not None
        or args.w3_queue32 is not None
        or args.batch_state is not None
        or any(
            (
                args.mtp,
                args.dflash,
                args.dflux,
                args.refill,
                args.prefill_ahead,
                args.skip_idle_experts,
                args.compact_jobs,
                args.compact_tail,
                args.native_head,
                args.screen_head,
                args.rust_screen,
                args.vector_state,
                args.vector_tiles,
                args.column_fma,
                args.mixed_panel,
                getattr(args, "group_ple", False),
                getattr(args, "row_norm", False),
                getattr(args, "group_qsa", False),
                args.rust_vocab32,
                args.rust_w3,
                args.rust_paired_experts,
                args.rust_vector_experts,
                args.rust_vector_attn,
            )
        )
    ):
        raise ValueError(
            "Use --bf16-batch128 with the original checkpoint, synchronous groups, 2048 positions per sequence, and no draft, screen, or conflicting tile or queue policy"
        )
    # GB10 shares physical memory with the desktop. Leave headroom even
    # when no file-backed n-gram rows were requested. The startup budget
    # never raises a tighter process or visible cgroup limit.
    if args.reserve_gib is None:
        args.reserve_gib = 20
    args.profile = "lossless-plus"
    args.batch_size = 128
    args.capacity = 2048
    args.prefill_group = getattr(args, "bf16_join", None) or 8
    args.expert_tile = args.attn_tile = 32
    args.rust_pack = args.rust_qkv = args.rust_attn_proj = args.rust_experts = True
    args.rust_gate_kv = args.retain_prefill = args.rust_mixer = args.rust_delta = True


def bf16_worker(runner, *, join=None):
    """Capture only the measured width. A final partial batch uses the ordinary path."""
    with runner.attention.rust_batch_state(period=8, warps=16):
        group = runner.batch(
            128, expert_tile=32, attn_tile=32, rust_mixer=True, rust_vocab32=True
        )
    if join is not None:
        return group.set_prefill_group(join, projections="bf16-cut")
    return group.set_prefill_group(8)


def wave_preset(args):
    """Require an explicit cyclic W3 model and a synchronous, full-score batch."""
    if (
        args.w3_batch128
        not in ("base", "fused", "grouped", "interleaved", "striped", "quad")
        or not (args.profile == "ring-mid" or args.cached)
        or args.engine == "classic"
        or args.batch_size not in (None, 128)
        or args.prefill_group not in (None, getattr(args, "w3_join", None) or 8)
        or args.capacity not in (None, 2048)
        or args.expert_tile not in (None, 32)
        or args.attn_tile not in (None, 32)
        or args.screen_bits is not None
        or args.w3_queue32 is not None
        or args.batch_state is not None
        or any(
            (
                args.bf16_batch128,
                args.mtp,
                args.dflash,
                args.dflux,
                args.refill,
                args.prefill_ahead,
                args.skip_idle_experts,
                args.compact_tail,
                args.native_head,
                args.screen_head,
                args.rust_screen,
                args.vector_state,
                args.vector_tiles,
                args.column_fma,
                args.mixed_panel,
                args.group_ple,
                args.row_norm,
                getattr(args, "group_qsa", False),
                args.rust_vocab32,
                args.rust_paired_experts,
                args.rust_vector_experts,
                args.rust_vector_attn,
                args.rust_attn_proj,
                args.rust_experts,
            )
        )
    ):
        raise ValueError(
            "Use --w3-batch128 with --profile ring-mid or its cache, 128 synchronous slots, 2048 positions, and no draft, screen, or separate graph policy"
        )
    args.batch_size = 128
    args.prefill_group = getattr(args, "w3_join", None) or 8
    args.capacity = 2048
    args.expert_tile = args.attn_tile = 32
    args.rust_mixer = args.compact_jobs = True
    args.rust_w3 = args.rust_gate_kv = args.rust_delta = args.retain_prefill = True


def queue_preset(args):
    """Keep both the numerical format and the graph variant explicit."""
    if getattr(args, "qsa_long_first", False) and not (
        getattr(args, "rust_group_qsa", False)
        or getattr(args, "w3_batch128", None)
        in ("grouped", "interleaved", "striped", "quad")
    ):
        raise ValueError(
            "Use --qsa-long-first with --rust-group-qsa or a grouped W3 batch"
        )
    join = getattr(args, "w3_join", None)
    if getattr(args, "w3_single_down", False) and join is None:
        raise ValueError("Use --w3-single-down with --w3-join")
    if getattr(args, "w3_chunk", False) and join is None:
        raise ValueError("Use --w3-chunk only with --w3-join 8 or 16")
    if join is not None and (
        type(join) is not int
        or join not in (8, 16)
        or (
            getattr(args, "w3_batch128", None) is None
            and getattr(args, "w3_queue32", None) is None
        )
    ):
        raise ValueError(
            "Use --w3-join 8 or 16 only with --w3-queue32 or --w3-batch128"
        )
    if getattr(args, "rust_group_qsa", False) and not getattr(args, "group_qsa", False):
        raise ValueError("Use --rust-group-qsa with --group-qsa")
    if getattr(args, "pack_state_exponents", False) and (
        getattr(args, "w3_queue32", None) is None
        or not getattr(args, "vector_state", False)
        or getattr(args, "batch_state", None) != "p8w16"
    ):
        raise ValueError(
            "Use --pack-state-exponents with --w3-queue32, --vector-state and --batch-state p8w16"
        )
    if getattr(args, "bf16_join", None) is not None and not getattr(
        args, "bf16_batch128", False
    ):
        raise ValueError("Use --bf16-join only with --bf16-batch128")
    if getattr(args, "w3_batch128", None) is not None:
        wave_preset(args)
        return
    if getattr(args, "bf16_batch128", False):
        bf16_preset(args)
        return
    name = args.w3_queue32
    if getattr(args, "group_qsa", False) and name is None:
        raise ValueError("Use --group-qsa with --w3-queue32")
    if getattr(args, "row_norm", False) and name is None:
        raise ValueError("Use --row-norm with --w3-queue32")
    if getattr(args, "group_ple", False) and name is None:
        raise ValueError("Use --group-ple with --w3-queue32")
    if getattr(args, "mixed_panel", False) and name not in ("paired", "both"):
        raise ValueError("Use --mixed-panel with --w3-queue32 paired or both")
    if getattr(args, "vector_state", False) and (
        name is None or args.batch_state != "p8w16"
    ):
        raise ValueError("Use --vector-state with --w3-queue32 and --batch-state p8w16")
    if getattr(args, "column_fma", False) and not getattr(args, "vector_tiles", False):
        raise ValueError("Use --column-fma with --vector-tiles")
    if getattr(args, "vector_tiles", False) and name is None:
        raise ValueError("Use --vector-tiles with --w3-queue32")
    if name is None:
        if args.batch_state is not None or getattr(args, "rust_vocab32", False):
            raise ValueError(
                "Use --batch-state and --rust-vocab32 only with --w3-queue32"
            )
        args.batch_size = 1 if args.batch_size is None else args.batch_size
        args.prefill_group = 1 if args.prefill_group is None else args.prefill_group
        return
    if (
        name not in W3_QUEUE32
        or (args.batch_state is not None and args.batch_state not in STATE_POLICIES)
        or not (args.profile == "ring-mid" or args.cached)
        or args.engine == "classic"
        or args.batch_size not in (None, 32)
        or args.capacity not in (None, 2048)
        or args.prefill_group not in (None, join or 8)
        or args.expert_tile not in (None, 32)
        or args.attn_tile not in (None, 32)
        or args.mtp
        or args.dflash
        or args.dflux
        or args.screen_head
        or args.screen_bits is not None
        or args.native_head
        or args.rust_screen
        or args.compact_jobs
        or args.compact_tail
        or args.prefill_ahead
        or args.rust_attn_proj
    ):
        raise ValueError(
            "Use --w3-queue32 with --profile ring-mid or its cache, "
            "32 slots, prefill group 8 or --w3-join, capacity 2048, no draft, screen, tail, lookahead or conflicting tiles"
        )
    args.batch_size = args.expert_tile = args.attn_tile = 32
    args.capacity = 2048
    args.prefill_group = join or 8
    args.refill = args.skip_idle_experts = args.rust_mixer = True
    args.rust_w3 = args.rust_gate_kv = args.rust_delta = args.retain_prefill = True


def prepare_queue32(
    runner,
    name,
    state,
    *,
    rust_vocab32=False,
    vector_state=False,
    pack_state_exponents=False,
    vector_tiles=False,
    column_fma=False,
    mixed_panel=False,
    group_ple=False,
    row_norm=False,
    group_qsa=False,
    rust_group_qsa=False,
):
    if type(rust_group_qsa) is not bool or (rust_group_qsa and group_qsa is not True):
        raise ValueError("Rust attention requires grouped QSA")
    if type(group_qsa) is not bool:
        raise ValueError("Expected a boolean grouped QSA switch")
    if type(row_norm) is not bool:
        raise ValueError("Expected a boolean row normalization switch")
    if type(group_ple) is not bool:
        raise ValueError("Expected a boolean grouped PLE switch")
    if type(mixed_panel) is not bool or (
        mixed_panel and name not in ("paired", "both")
    ):
        raise ValueError("Use mixed BF16 operands with a paired INT8 panel")
    if type(column_fma) is not bool or (column_fma and vector_tiles is not True):
        raise ValueError("Column-first FMA requires vector W3 tiles")
    if type(vector_tiles) is not bool:
        raise ValueError("Expected a boolean vector tile switch")
    if type(pack_state_exponents) is not bool or (
        pack_state_exponents and vector_state is not True
    ):
        raise ValueError("Exponent packing requires vector state")
    if type(vector_state) is not bool or (vector_state and state != "p8w16"):
        raise ValueError("Use a boolean vector setting with p8w16")
    if type(rust_vocab32) is not bool:
        raise ValueError("Expected a boolean vocabulary switch")
    if name not in W3_QUEUE32 or (state is not None and state not in STATE_POLICIES):
        raise ValueError("Unknown W3 queue setting")
    return runner.w3_queue32(
        planar=name in ("planar", "both"),
        paired=name in ("paired", "both"),
        state=STATE_POLICIES.get(state),
        **({"rust_vocab32": True} if rust_vocab32 else {}),
        **({"vector_state": True} if vector_state else {}),
        **({"pack_state_exponents": True} if pack_state_exponents else {}),
        **({"vector_tiles": True} if vector_tiles else {}),
        **({"column_fma": True} if column_fma else {}),
        **({"mixed_panel": True} if mixed_panel else {}),
        **({"group_ple": True} if group_ple else {}),
        **({"row_norm": True} if row_norm else {}),
        **({"group_qsa": True} if group_qsa else {}),
        **({"rust_group_qsa": True} if rust_group_qsa else {}),
    )


def grouped_conditions(args):
    if getattr(args, "rust_screen", False) and (
        getattr(args, "screen_bits", None) != 4
        or not (
            16 <= args.batch_size <= 128
            or (args.batch_size == 1 and getattr(args, "wide_suffix", False))
        )
    ):
        raise ValueError(
            "Use --rust-screen with --screen-bits 4 and 16..128 slots or --rust-mtp7 --wide-suffix"
        )
    attn = getattr(args, "attn_tile", 16)
    batch_attention = 17 <= args.batch_size <= 128
    linked_attention = (
        args.batch_size == 1
        and getattr(args, "double_suffix", False)
        and getattr(args, "mtp", None) == "wide"
        and _suffix_capacity(getattr(args, "capacity", None))
    )
    lossless_attention = (
        batch_attention or (linked_attention and getattr(args, "rust_experts", False))
    ) and getattr(args, "rust_attn_proj", False)
    packed_attention = _packed_request(args) and (
        batch_attention or (linked_attention and getattr(args, "rust_int8", False))
    )
    if (
        type(attn) is not int
        or attn not in (16, 32)
        or (
            attn == 32
            and (
                not (lossless_attention or packed_attention)
                or getattr(args, "rust_vector_attn", False)
            )
        )
    ):
        raise ValueError(
            "Use --attn-tile 32 with 17..128 compatible requests or --double-suffix and packed --rust-int8 or ordinary --rust-attn-proj"
        )
    mixer = getattr(args, "rust_mixer", False)
    if type(mixer) is not bool or (
        mixer
        and not (
            (getattr(args, "rust_experts", False) or _packed_request(args))
            and (
                17 <= args.batch_size <= 128
                or (
                    args.batch_size == 1
                    and getattr(args, "double_suffix", False)
                    and args.mtp == "wide"
                    and _suffix_capacity(args.capacity)
                )
            )
        )
    ):
        raise ValueError(
            "Use --rust-mixer with lossless or packed weights and 17..128 requests or --double-suffix"
        )
    tile = getattr(args, "expert_tile", 8)
    if (
        type(tile) is not int
        or tile not in (8, 32)
        or (
            tile == 32
            and (
                not (
                    17 <= args.batch_size <= 128
                    or (
                        args.batch_size == 1
                        and getattr(args, "double_suffix", False)
                        and args.mtp == "wide"
                        and (
                            getattr(args, "rust_experts", False)
                            or _packed_request(args)
                        )
                        and _suffix_capacity(args.capacity)
                    )
                )
                or getattr(args, "rust_paired_experts", False)
                or getattr(args, "rust_vector_experts", False)
            )
        )
    ):
        raise ValueError(
            "Use --expert-tile 32 with 17..128 requests or --double-suffix, using ordinary --rust-experts or cyclic or microscaled experts"
        )
    if getattr(args, "compact_jobs", False) and not (
        tile == 32 and 33 <= args.batch_size <= 128
    ):
        raise ValueError(
            "Use --compact-jobs with --expert-tile 32 and 33..128 requests"
        )
    if getattr(args, "compact_tail", False) and (
        not getattr(args, "refill", False) or not 17 <= args.batch_size <= 64
    ):
        raise ValueError("Use --compact-tail with --refill and 17..64 slots")
    ahead = getattr(args, "prefill_ahead", 0)
    if (
        type(ahead) is not int
        or not 0 <= ahead <= 256
        or (ahead and not getattr(args, "refill", False))
    ):
        raise ValueError("Use --prefill-ahead 1..256 with --refill")
    if getattr(args, "prefill_group", 1) > 1 and (
        args.batch_size < 2
        or not (getattr(args, "rust_experts", False) or _packed_request(args))
        or args.capacity != 2048
    ):
        raise ValueError(
            "Use --prefill-group with at least two slots, lossless Rust, cyclic Rust or microscaled experts and --capacity 2048"
        )
    if getattr(args, "skip_idle_experts", False) and not 17 <= args.batch_size <= 64:
        raise ValueError("Use --skip-idle-experts with 17..64 slots")
    if getattr(args, "refill", False) and (
        args.batch_size < 2 or args.capacity != 2048
    ):
        raise ValueError("Use --refill with at least two slots and --capacity 2048")
    if args.batch_size > 1 and (args.mtp or args.dflash or args.engine == "classic"):
        raise ValueError("Concurrent prompts use the stream engine without a draft")
    if args.batch_size > 16 and (
        not (getattr(args, "rust_experts", False) or _packed_request(args))
        or args.capacity != 2048
    ):
        raise ValueError(
            "17..128 prompts require a Rust expert layout and --capacity 2048"
        )


def group_records(group, index, sources, outputs, arrivals, start, end):
    if (
        len(outputs) != len(sources)
        or not outputs
        or not all(outputs)
        or len(arrivals) != max(map(len, outputs))
        or not start < end
        or not start <= arrivals[0] <= arrivals[-1] <= end
        or any(a >= b for a, b in itertools.pairwise(arrivals))
    ):
        raise RuntimeError("Incomplete synchronous request trace")
    elapsed = (end - start) / 1e9
    total = sum(map(len, outputs))
    for j, (x, ids) in enumerate(zip(sources, outputs, strict=True)):
        size = len(ids)
        finished = arrivals[size - 1]
        yield {
            "batch_index": group,
            "request_index": index + j,
            "batch_size": len(outputs),
            "slot": j,
            "batch_tokens": total,
            "batch_tok_s": total / elapsed,
            "ttft_seconds": (arrivals[0] - start) / 1e9,
            "finished_seconds": (finished - start) / 1e9,
            "total_seconds": elapsed,
            "decode_tok_s": (size - 1) * 1e9 / (finished - arrivals[0])
            if size > 1
            else None,
            "generated_ids": ids,
            "prompt_tokens": x.size(1),
            "eos": ids[-1] in (248044, 248046),
        }


def queue_records(width, sources, outputs, events, steps, start, end):
    if not (
        len(sources) == len(outputs) == len(events) >= width >= 2
        and end > start
        and all(outputs)
        and max(x["last_step"] for x in events) == steps
    ):
        raise RuntimeError("Incomplete refill trace")
    elapsed = (end - start) / 1e9
    total = sum(len(x) for x in outputs)
    for i, (x, ids, event) in enumerate(zip(sources, outputs, events, strict=True)):
        admission, first, last = (event[k] for k in ("start_ns", "first_ns", "last_ns"))
        if not (
            start <= admission <= first <= last <= end
            and 0 <= event["slot"] < width
            and 0 <= event["first_step"] <= event["last_step"] <= steps
            and event["last_step"] - event["first_step"] == len(ids) - 1
            and (len(ids) == 1) == (first == last)
        ):
            raise RuntimeError("Inconsistent slot or clock")
        details = {}
        if "admit_ns" in event:
            assigned = event["admit_ns"]
            if not (
                first <= assigned <= end
                and 0 <= event["prepared_step"] <= event["first_step"]
                and (len(ids) == 1 or assigned <= event["second_ns"] <= last)
            ):
                raise RuntimeError("Unexpected prefill window timing")
            details.update(
                prefill_start_seconds=(admission - start) / 1e9,
                decode_admission_seconds=(assigned - start) / 1e9,
                prepared_step=event["prepared_step"],
                second_token_seconds=(event["second_ns"] - start) / 1e9
                if len(ids) > 1
                else None,
            )
        yield {
            **details,
            "refill": True,
            "batch_index": 0,
            "request_index": i,
            "batch_size": width,
            "slot": event["slot"],
            "first_step": event["first_step"],
            "last_step": event["last_step"],
            "batch_tokens": total,
            "batch_tok_s": total / elapsed,
            "admission_seconds": (admission - start) / 1e9,
            "ttft_seconds": (first - start) / 1e9,
            "finished_seconds": (last - start) / 1e9,
            "total_seconds": elapsed,
            "decode_tok_s": (len(ids) - 1) * 1e9 / (last - first)
            if len(ids) > 1
            else None,
            "generated_ids": ids,
            "prompt_tokens": x.size(1),
        }


def w3_prefill(worker, join, *, chunks=False):
    if type(chunks) is not bool or (chunks and join is None):
        raise ValueError("Select --w3-join for the short DeltaNet prefill")
    if join is None:
        return worker
    if type(join) is not int or join not in (8, 16):
        raise ValueError("Expected --w3-join 8 or 16")
    return worker.set_prefill_group(join, projections="chunk" if chunks else "cut")


def _groups(runner, inputs, args):
    def prepare(width):
        if width == 128 and getattr(args, "w3_batch128", None) is not None:
            worker = runner.w3_batch128(
                fused=args.w3_batch128 != "base",
                **(
                    {"grouped": True}
                    if args.w3_batch128 in ("grouped", "interleaved", "striped", "quad")
                    else {}
                ),
                **(
                    {"interleaved": True}
                    if args.w3_batch128 in ("interleaved", "striped", "quad")
                    else {}
                ),
                **({"striped": True} if args.w3_batch128 == "striped" else {}),
                **({"quad": True} if args.w3_batch128 == "quad" else {}),
            )
            return w3_prefill(
                worker,
                getattr(args, "w3_join", None),
                chunks=getattr(args, "w3_chunk", False),
            )
        if width == 128 and getattr(args, "bf16_batch128", False):
            return bf16_worker(runner, join=getattr(args, "bf16_join", None))
        if getattr(args, "w3_queue32", None) is not None:
            worker = prepare_queue32(
                runner,
                args.w3_queue32,
                args.batch_state,
                rust_vocab32=getattr(args, "rust_vocab32", False),
                vector_state=getattr(args, "vector_state", False),
                pack_state_exponents=getattr(args, "pack_state_exponents", False),
                vector_tiles=getattr(args, "vector_tiles", False),
                column_fma=getattr(args, "column_fma", False),
                mixed_panel=getattr(args, "mixed_panel", False),
                group_ple=getattr(args, "group_ple", False),
                row_norm=getattr(args, "row_norm", False),
                group_qsa=getattr(args, "group_qsa", False),
                rust_group_qsa=getattr(args, "rust_group_qsa", False),
            )
            return w3_prefill(
                worker,
                getattr(args, "w3_join", None),
                chunks=getattr(args, "w3_chunk", False),
            )
        options = {}
        if width > 16:
            if getattr(args, "skip_idle_experts", False):
                options["skip_idle"] = True
            if getattr(args, "expert_tile", 8) == 32:
                options["expert_tile"] = 32
                if width > 32 and getattr(args, "compact_jobs", False):
                    options["compact_jobs"] = True
            if getattr(args, "attn_tile", 16) == 32:
                options["attn_tile"] = 32
            if getattr(args, "rust_mixer", False):
                options["rust_mixer"] = True
        if width >= 16 and getattr(args, "rust_screen", False):
            options["rust_screen"] = True
        worker = runner.batch(width, **options)
        if getattr(args, "prefill_group", 1) > 1:
            worker.set_prefill_group(args.prefill_group)
        if getattr(args, "compact_tail", False):
            worker.enable_compact_tail()
        return worker

    if getattr(args, "refill", False):
        worker = prepare(args.batch_size)
        torch.cuda.synchronize()
        start = perf_counter_ns()
        ahead = getattr(args, "prefill_ahead", 0)
        options = {"prefill_ahead": ahead} if ahead else {}
        outputs, _ = worker.generate_queue(inputs, args.max_new_tokens, **options)
        torch.cuda.synchronize()
        end = perf_counter_ns()
        for row in queue_records(
            args.batch_size,
            inputs,
            outputs,
            worker.events,
            worker.queue_steps,
            start,
            end,
        ):
            if ahead:
                row["prefill_ahead"] = ahead
            if getattr(args, "compact_tail", False):
                row["compact_tail"] = True
                row["width_changes"] = [change[:3] for change in worker.transitions]
                row["slot_moves"] = [
                    [step, src, dst]
                    for step, _, _, moves in worker.transitions
                    for index, src, dst in moves
                    if index == row["request_index"]
                ]
            yield row
        return
    # The final group uses its own width. Do not pad, duplicate or cache prompts.
    worker = None
    prepared = 0
    for group, i in enumerate(range(0, len(inputs), args.batch_size)):
        xs = inputs[i : i + args.batch_size]
        width = len(xs)
        if width > 1 and width != prepared:
            # Release the preceding group before allocating a shorter tail.
            worker = None
            worker = prepare(width)
            prepared = width
        timer = Timer()
        torch.cuda.synchronize()
        start = perf_counter_ns()
        if width == 1:
            ids, _ = runner.generate(xs[0], args.max_new_tokens, streamer=timer)
            outputs = [ids]
            arrivals = [round(t * 1e9) for t in timer.times[1:]]
        else:
            outputs, _ = worker.generate(xs, args.max_new_tokens)
            arrivals = worker.arrivals
        torch.cuda.synchronize()
        end = perf_counter_ns()
        yield from group_records(group, i, xs, outputs, arrivals, start, end)


def concurrent(runner, tok, inputs, args, *, budget=None):
    for row in _groups(runner, inputs, args):
        text = tok.decode(row["generated_ids"], skip_special_tokens=True)
        if args.jsonl:
            row.update(
                engine="stream",
                profile=args.profile or "user-cache",
                thinking=args.thinking,
                draft=None,
                proposal_depth=0,
                proposals=0,
                matches=0,
                verified_proposals=0,
                verification_blocks=0,
                adaptive=False,
                screen_head=args.screen_head,
                screen_bits=args.screen_bits,
                **(
                    {"native_head": True} if getattr(args, "native_head", False) else {}
                ),
                skip_idle_experts=getattr(args, "skip_idle_experts", False)
                and row["batch_size"] > 16,
                rust_experts=args.rust_experts,
                rust_qkv=args.rust_qkv,
                rust_gate_kv=args.rust_gate_kv,
                gate_kv_bytes=getattr(runner, "gate_kv_bytes", 0),
                prefill_bytes=getattr(runner, "prefill_bytes", 0),
                text=text,
            )
            if getattr(args, "rust_delta", False):
                row["rust_delta"] = True
                row["delta_bytes"] = runner.delta_bytes
            if getattr(args, "rust_cyclic", False):
                row["rust_cyclic"] = True
            if getattr(args, "rust_w3", False):
                row["rust_w3"] = True
            if getattr(args, "rust_h16", False):
                row["rust_h16"] = True
                if getattr(args, "h16_shared", False):
                    row["h16_shared"] = True
                if getattr(args, "h16_table", False):
                    row["h16_table"] = True
            if getattr(args, "expert_tile", 8) == 32:
                row["expert_tile"] = 32 if row["batch_size"] > 16 else 8
                if getattr(args, "compact_jobs", False):
                    row["compact_jobs"] = row["batch_size"] > 32
            if getattr(args, "prompt_ids", False):
                row["prompt_ids"] = True
            if getattr(args, "attn_tile", 16) == 32:
                row["attn_tile"] = 32 if row["batch_size"] > 16 else 16
            if getattr(args, "rust_mixer", False):
                row["rust_mixer"] = row["batch_size"] > 16
            if getattr(args, "rust_screen", False):
                row["rust_screen"] = row["batch_size"] >= 16
            if getattr(args, "prefill_group", 1) > 1:
                row["prefill_group"] = args.prefill_group
            if getattr(args, "w3_join", None) is not None:
                if getattr(args, "w3_single_down", False):
                    row["w3_single_down_requested"] = (
                        row["batch_size"] == args.batch_size
                    )
                if getattr(args, "w3_chunk", False):
                    row["w3_chunk_requested"] = row["batch_size"] == args.batch_size
                row["w3_join"] = (
                    args.w3_join if row["batch_size"] == args.batch_size else None
                )
            if getattr(args, "qsa_long_first", False):
                row["qsa_long_first_requested"] = row["batch_size"] == args.batch_size
            if getattr(args, "rust_attn_proj", False):
                row["rust_attn_proj"] = True
            if getattr(args, "rust_paired_experts", False):
                row["rust_paired_experts"] = True
            if budget is not None:
                row["cuda_budget"] = gb10_memory.report(torch.cuda, budget)
            if getattr(args, "w3_batch128", None) is not None:
                full = row["batch_size"] == 128
                row["w3_batch128"] = args.w3_batch128 if full else None
                row["vector_tiles"] = row["rust_vocab32"] = full
                row["batch_state"] = (
                    "p8w16"
                    if full
                    else ("triton" if row["batch_size"] > 1 else "single")
                )
                row["row_norm"] = row["group_ple"] = row["mixed_panel"] = (
                    full and args.w3_batch128 != "base"
                )
                if args.w3_batch128 == "striped" and full:
                    row["batch_state"] = "p8w4"
                if args.w3_batch128 in ("interleaved", "striped", "quad"):
                    row["interleaved"] = full
                if args.w3_batch128 == "quad":
                    row["quad"] = full
                if args.w3_batch128 in ("grouped", "interleaved", "striped", "quad"):
                    row["group_qsa"] = row["rust_group_qsa"] = full
                    row["vector_state"] = row["pack_state_exponents"] = full
            if getattr(args, "bf16_batch128", False):
                full = row["batch_size"] == 128
                row["bf16_batch128"] = full
                if getattr(args, "bf16_join", None) is not None:
                    row["bf16_join"] = args.bf16_join if full else None
                row["rust_vocab32"] = full
                row["batch_state"] = (
                    "p8w16"
                    if full
                    else ("triton" if row["batch_size"] > 1 else "single")
                )
            if getattr(args, "w3_queue32", None) is not None:
                row["w3_queue32"] = args.w3_queue32
                row["batch_state"] = args.batch_state or "triton"
                if getattr(args, "rust_vocab32", False):
                    row["rust_vocab32"] = True
                for mode in (
                    "vector_state",
                    "pack_state_exponents",
                    "vector_tiles",
                    "column_fma",
                    "mixed_panel",
                    "group_ple",
                    "row_norm",
                    "group_qsa",
                    "rust_group_qsa",
                ):
                    if getattr(args, mode, False):
                        row[mode] = True
            for flag in ("rust_vector_experts", "rust_vector_attn"):
                if getattr(args, flag, False):
                    row[flag] = True
            print(json.dumps(row, ensure_ascii=False, allow_nan=False), flush=True)
        else:
            print(text, flush=True)


def _prefill_dispatch(counters, before):
    """Python dispatches for just this request. CUDA graph replays bypass hooks."""
    return {
        key: {
            op: n - before[key].get(op, 0)
            for op, n in ctr.items()
            if n > before[key].get(op, 0)
        }
        for key, ctr in counters.items()
    }


@contextmanager
def _linked_options(api, args):
    """Keep linked projections scoped to one decoder, including capture failures."""
    with ExitStack() as linked:
        if getattr(args, "short_residual", None):
            linked.enter_context(api.short_residual(args.short_residual))
        if getattr(args, "linked_commit", False):
            linked.enter_context(api.front.linked_commit())
        if getattr(args, "bf16_tile_vectors", False):
            linked.enter_context(api.front.ranked_jobs(bf16_vectors=True))
        elif getattr(args, "ranked_jobs", False):
            linked.enter_context(api.front.ranked_jobs())
        elif getattr(args, "expert_major", False):
            linked.enter_context(
                api.front.ranked_jobs(
                    expert_major=True,
                    width=64 if getattr(args, "expert_64", False) else 32,
                )
            )
        if getattr(args, "linked_ple", False):
            linked.enter_context(api.linked_ple())
        if getattr(args, "ahead_grams", False):
            linked.enter_context(api.ahead_grams())
        if getattr(args, "graph_grams", None) is not None:
            linked.enter_context(api.graph_gram_reads(args.graph_grams))
        if getattr(args, "reuse_preflight", False):
            linked.enter_context(
                api.front.reuse_preflight(shared=True, device=True, fast=True)
                if getattr(args, "fast_preflight", False)
                else api.front.reuse_preflight(shared=True, device=True)
                if getattr(args, "device_preflight", False)
                else api.front.reuse_preflight(shared=True)
                if getattr(args, "share_preflight", False)
                else api.front.reuse_preflight()
            )
        if getattr(args, "narrow_int8", False):
            linked.enter_context(api.front.narrow_int8())
        if getattr(args, "w3_narrow", False):
            linked.enter_context(api.front.narrow_experts())
            if gate := getattr(args, "w3_gate", None):
                linked.enter_context(
                    api.front._gated_experts(gate[:-1], warps=int(gate[-1]))
                )
        if args.linked_layout:
            linked.enter_context(
                api.front.linked_attention(args.linked_layout, prepared=True)
                if getattr(args, "prepare_int8", False)
                else api.front.linked_attention(args.linked_layout)
            )
        elif args.linked_mixed:
            linked.enter_context(api.front.paired_panel(mixed=True))
        if args.linked_vocab32:
            linked.enter_context(api.front.linked_vocab32())
        if args.linked_bf16:
            linked.enter_context(api.front.linked_bf16(layout=args.bf16_panel))
        if args.linked_vocab128:
            linked.enter_context(
                api.front.linked_vocab128(prepared=True)
                if getattr(args, "prepare_vocab", False)
                else api.front.linked_vocab128()
            )
        if args.linked_experts:
            linked.enter_context(api.front.linked_experts(args.linked_experts))
        if args.linked_rows:
            linked.enter_context(api.front.linked_rows(args.linked_rows))
        if args.linked_state:
            linked.enter_context(api.front.linked_state())
        if args.linked_qsa:
            linked.enter_context(
                api.front.linked_qsa(fixed=args.qsa_fixed)
                if getattr(args, "qsa_fixed", None) is not None
                else api.front.linked_qsa(bands=True)
                if args.qsa_bands
                else api.front.linked_qsa()
            )
        if args.linked_shared:
            linked.enter_context(api.front.linked_shared())
        yield


def _prompt_projections(api, n, width):
    if n >= 8192 and width in (96, 128):
        return api.front._projection_rows(width, width)
    return nullcontext()


def _prompt_projection_record(hits, n, args):
    # expand() replaces the preset name with explicit options before loading.
    # Use the validated execution mode, including a W3 cache with no profile.
    if args.bf16_prefill == "staged":
        mode = "bf16"
    elif args.rust_w3 and args.fused_gate_prefill:
        mode = "w3"
    else:
        raise ValueError("Missing staged BF16 or W3 prompt projection")
    return _prompt_projection_stats(hits, n, mode, args.prompt_rows)


def _prompt_projection_stats(hits, n, mode, width):
    """Count both Rust launches for each layer, ignoring unrelated decode calls."""
    if (
        mode not in ("w3", "bf16")
        or type(width) is not int
        or width not in (64, 96, 128)
    ):
        raise ValueError("Expected a supported GB10 prompt projection")
    kind = "exp" if mode == "bf16" else "w3"
    expected = 40 if n >= 8192 else 0
    for group in ("exp", "w3"):
        for size in (64, 96, 128):
            # Short requests keep their old plan, which can also contain
            # 64-row jobs. Only count launches for the long-prompt option.
            if size == 64 and not expected:
                continue
            block = "fused_long" if size == 64 else f"rows{size}"
            goal = expected if group == kind and size == width else 0
            if any(
                hits.count(f"{group}_{block}_{side}") != goal for side in ("up", "down")
            ):
                raise RuntimeError("Unexpected expert projections for --prompt-rows")
    return {"prompt_rows_requested": width, "prompt_rows_layers": expected}


def main(*, loader=None, after_requests=None):
    """Allow an offline audit after the last timed request of one stream."""
    if loader is None:
        loader = package
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Local Qwen4-35B-A3B snapshot")
    parser.add_argument(
        "prompts",
        nargs="*",
        help="Zero or more prompts. Default reads one prompt from stdin.",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--profile",
        choices=[
            "lossless-plus",
            "microscale",
            "blend4",
            "spread4",
            "channel4",
            "expert4",
            "expert35",
            "spectral4",
            "variance4",
            *SIGNS,
            *MIXED,
            *UNIFORM,
        ],
    )
    group.add_argument(
        "--cached", type=Path, help="Load a trusted private cache of a lossy model"
    )
    parser.add_argument(
        "--save-cache", type=Path, help="Save a new, private cache before interleaving"
    )
    parser.add_argument(
        "--rust-cyclic",
        action="store_true",
        help="Use CUDA Rust for both W2 and W3 bare cyclic projections in ring-fit3 and cyclic-fit3",
    )
    parser.add_argument(
        "--bf16-prefill",
        choices=("fused", "staged"),
        help="On --spark bf16, fuse the prompt mixer, DeltaNet, residual and QSA operations. Staged also reads lossless BF16 experts directly and fuses routing and SiLU.",
    )
    parser.add_argument(
        "--fused-gate-prefill",
        action="store_true",
        help="Fuse W3 prompt gathering, expert up projections and BF16 SiLU products in CUDA Rust. Implies --staged-prefill. Fresh single-stream prompts only.",
    )
    parser.add_argument(
        "--staged-prefill",
        action="store_true",
        help="Prepare 50 MiB of FP16 column factors once and use staged CUDA Rust prompt projections on one W3 stream. Implies --rust-w3.",
    )
    parser.add_argument(
        "--rust-w3",
        action="store_true",
        help="Use a CTA-shared CUDA Rust pair dictionary for bare cyclic W3 and the bare part of partial H16 profiles",
    )
    parser.add_argument(
        "--rust-h16",
        action="store_true",
        help="Enable the Rust expert kernel on classic W3 H16. Stream selects it automatically.",
    )
    parser.add_argument(
        "--h16-shared",
        action="store_true",
        help="Stage cyclic pairs in shared memory for Rust H16. Implies --rust-h16.",
    )
    parser.add_argument(
        "--h16-table",
        action="store_true",
        help="Use the 64 KiB Walsh table for W3 H16 expert MMA. Implies --rust-h16.",
    )
    parser.add_argument("--records", type=Path, default=DEFAULT_RECORDS)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--jsonl", action="store_true")
    parser.add_argument(
        "--prompt-ids",
        action="store_true",
        help="Use comma-separated Qwen4 IDs for each prompt (or stdin). Skips the entire chat template.",
    )
    parser.add_argument(
        "--prefill-group",
        type=int,
        choices=range(1, 17),
        metavar="1..16",
        help="Share routed expert reads across adjacent prompt prefills. Use lossless Rust, cyclic Rust or microscaled experts in a 2048-position batch.",
    )
    parser.add_argument(
        "--attn-tile",
        type=int,
        choices=(16, 32),
        help="Share INT8 inputs and outputs across request stripes or consecutive 16-position verification tiles. Linked tiles need --double-suffix and --rust-int8. For lossless inputs use --rust-attn-proj.",
    )
    parser.add_argument(
        "--rust-mixer",
        action="store_true",
        help="Share both lossless or INT8 residual projections across concurrent requests or linked verification",
    )
    parser.add_argument(
        "--compact-jobs",
        action="store_true",
        help="Pack nonempty expert jobs on GPU with --expert-tile 32 for 33..128 requests",
    )
    parser.add_argument(
        "--expert-tile",
        type=int,
        choices=(8, 32),
        help="Share each ordinary lossless, cyclic or microscaled Rust expert across up to 32 positions with 17..128 concurrent requests or --double-suffix",
    )
    parser.add_argument(
        "--skip-idle-experts",
        action="store_true",
        help="Skip the routed experts of finished rows in 17..64-slot groups. Smaller final groups keep their ordinary router.",
    )
    parser.add_argument(
        "--compact-tail",
        action="store_true",
        help="Use smaller CUDA graphs after the final admission in a 17..64-slot refill queue.",
    )
    parser.add_argument(
        "--prefill-ahead",
        type=int,
        default=0,
        metavar="N",
        help="Prepare N prompts at a time before slot assignment (1..256, requires --refill). Keeps up to N independent extra prompt caches. Disabled by default.",
    )
    parser.add_argument(
        "--refill",
        action="store_true",
        help="Give the next prompt to each vacant decode slot, in input order. Requires a 2048-token cache and at least one prompt per slot.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        choices=range(1, 129),
        metavar="1..128",
        help="Group prompts without a draft. Above 16, use lossless, cyclic W2/W3 or microscale Rust experts with capacity 2048. Above 64, omit --skip-idle-experts and --compact-tail.",
    )
    parser.add_argument(
        "--engine",
        choices=("auto", "stream", "classic"),
        default="auto",
        help="Auto uses stream for the full 273-projection layout and classic otherwise.",
    )
    parser.add_argument(
        "--thinking", action="store_true", help="Enable the model's thinking template."
    )
    proposals = parser.add_mutually_exclusive_group()
    proposals.add_argument(
        "--mtp",
        type=int,
        choices=(1, 2, 3),
        help="Greedy verification of local MTP proposals.",
    )
    proposals.add_argument(
        "--mtp-auto",
        action="store_const",
        dest="mtp",
        const="auto",
        help="Use the local MTP head to draft between one and five tokens.",
    )
    proposals.add_argument(
        "--mtp-wide",
        action="store_const",
        dest="mtp",
        const="wide",
        help="Use the seven-proposal MTP policy. Requires two additional verifier graphs.",
    )
    proposals.add_argument(
        "--rust-mtp7",
        action="store_const",
        dest="mtp",
        const="rust7",
        help=(
            "Single-request lossless GB10 setup: --mtp-wide --rust-draft "
            "--mtp-bits 8 4 --rust-experts --rust-qkv --rust-gate-kv "
            "--screen-bits 4 --retain-prefill. Requires all four local kernels."
        ),
    )
    proposals.add_argument(
        "--rust-32k",
        action="store_const",
        dest="mtp",
        const="rust32k",
        help=(
            "Single-stream BF16 with 32768 positions, lossless Rust import, "
            "fused prefill and MTP7 with up to 127 suffix proposals. "
            "Requires all four local kernels. Large tables benefit most."
        ),
    )
    parser.add_argument(
        "--signed-panel",
        choices=(2, 3, 4, 5, 6, 7, 8, 16),
        action="append",
        type=int,
        default=[],
        help="Group equal expert choices at this MTP width on sign31 or walsh84. Repeat to choose several widths.",
    )
    proposals.add_argument(
        "--rust-int8-mtp7",
        action="store_const",
        dest="mtp",
        const="int8-7",
        help=(
            "Single-request MTP7 with Rust INT8 attention, DeltaNet and PLE. "
            "Explicitly choose packed weights such as --profile channel4 or --cached FILE. "
            "Lossy relative to BF16."
        ),
    )
    proposals.add_argument(
        "--dflux",
        type=Path,
        metavar="DIR",
        help="Local Qwen4 DFlux proposals with CUDA Rust lookup and adaptive target verification. Capacity 2048.",
    )
    parser.add_argument(
        "--dflux-compact-kv",
        action="store_true",
        help="Select an eight-row DFlux graph by live KV length. Implies --dflux-shared-graph.",
    )
    parser.add_argument(
        "--dflux-shared-graph",
        action="store_true",
        help="Use one fixed-width DFlux CUDA graph for all committed lengths.",
    )
    parser.add_argument(
        "--dflux-cost",
        type=int,
        choices=(4, 8, 20, 24),
        help="Estimated extra cost per additional DFlux verification position in percent (default 8).",
    )
    parser.add_argument(
        "--dflux-bits",
        type=int,
        choices=(4, 8),
        help="Pack Q/O and MLP inside the DFlux draft only.",
    )
    proposals.add_argument(
        "--dflash",
        type=Path,
        metavar="DIR",
        help="Local qualified RadixArk DFlash2 snapshot.",
    )
    parser.add_argument(
        "--dflash-depth",
        type=int,
        choices=range(1, 8),
        help="Parallel proposals, default 7.",
    )
    parser.add_argument(
        "--adaptive",
        action="store_true",
        help="Verify 1, 2, 3, 5 or 7 parallel proposals based on draft confidence.",
    )
    parser.add_argument(
        "--capacity",
        type=int,
        choices=(2048, 4096, 8192, 16384, 32768),
        help="Fixed cache allocation. Above 2048, only supported by the stream decoder.",
    )
    parser.add_argument(
        "--mtp-thresholds",
        type=float,
        nargs=2,
        metavar=("KEEP", "EXTEND"),
        help="Adaptive MTP7 cumulative score thresholds, 0 <= KEEP <= EXTEND <= 1. Defaults to 0.45 and 0.75.",
    )
    parser.add_argument(
        "--rust-embeddings",
        action="store_true",
        help="Losslessly repack token rows and signed W3 PLE scales after loading. Use --profile microscale or another W3 PLE model.",
    )
    parser.add_argument(
        "--rust-shortlist",
        action="store_true",
        help="Use CUDA Rust single-row W1A8 and unsorted BF16 top-128 indices with adaptive binary MTP. Preserve vocabulary and target verification.",
    )
    parser.add_argument(
        "--draft-ko-prefix",
        type=int,
        choices=(8192, 16384, 32768, 65536),
        help="Search the prefix, Hangul pieces and extra rows in adaptive binary MTP or DFlux",
    )
    parser.add_argument(
        "--draft-tiers",
        action="store_true",
        help="Use the smaller 32768 prefix until the prompt or a verified token needs a row unique to the 65536 prefix",
    )
    parser.add_argument(
        "--mtp-bits",
        nargs=2,
        type=int,
        choices=(4, 8),
        metavar=("QO", "EXPERTS"),
        help="Pack MTP proposal Q/O and routed experts at 4 or 8 bits each (requires --rust-draft)",
    )
    parser.add_argument(
        "--rust-trellis-fit",
        action="store_true",
        help="Convert W2/W3 experts and n-grams with CUDA Rust. Profiles: "
        + ", ".join(sorted(TRELLIS_FIT)),
    )
    parser.add_argument(
        "--rust-expert-fit",
        action="store_true",
        help="Build expert4 or expert35 using CUDA Rust for Viterbi search and signed W3 scale fitting",
    )
    parser.add_argument(
        "--rust-pack",
        action="store_true",
        help="Use the CUDA Rust BF16 encoder while loading lossless-plus",
    )
    parser.add_argument(
        "--mapped-pack",
        action="store_true",
        help="Stage and verify BF16 expert packing on GB10 (implies --rust-pack)",
    )
    parser.add_argument(
        "--pinned-experts",
        action="store_true",
        help="Read the CPU copy directly from pinned scratch during --mapped-pack",
    )
    parser.add_argument(
        "--expert-pages",
        choices=("populate-read", "read"),
        help="Read mapped expert pages on CPU before CUDA Rust packing (requires --mapped-pack)",
    )
    parser.add_argument(
        "--mapped-grams",
        action="store_true",
        help="Stage BF16 n-gram rows on CPU (needs C11 cc). Use one immutable checkpoint per worker.",
    )
    parser.add_argument(
        "--count-hint",
        action="store_true",
        help="Use a possible list count only to shrink a periodic proposal, retaining full target verification.",
    )
    parser.add_argument(
        "--compact-draft-graphs",
        action="store_true",
        help="Capture draft lengths 0..16 and powers of two for --spark. Other accepted lengths run the same draft body directly.",
    )
    parser.add_argument(
        "--linked-commit",
        action="store_true",
        help="Use one CUDA Rust grid to commit linked verifier state (--spark with --device-preflight).",
    )
    parser.add_argument(
        "--linked-ple",
        action="store_true",
        help="Share PLE keys and values over 32 linked verification positions (--spark bf16 or w3)",
    )
    parser.add_argument(
        "--ahead-grams",
        action="store_true",
        help="Stage causal n-gram rows on a second stream during layer zero (BF16 Rust MTP7)",
    )
    parser.add_argument(
        "--graph-grams",
        choices=("recent", "always"),
        help="Advise Linux page reads for CPU n-gram lookups in captured graphs (requires --mapped-grams)",
    )
    parser.add_argument(
        "--prefetch-grams",
        action="store_true",
        help="Advise batched Linux page reads for eager BF16 lookups (requires --mapped-grams)",
    )
    parser.add_argument(
        "--direct-read",
        choices=("mmap", "pread"),
        help="Let safetensors use its pinned CUDA staging buffer for lossless-plus",
    )
    parser.add_argument(
        "--rust-experts",
        action="store_true",
        help="Use lossless 11.5-bit expert tiles plus a literal table (GB10 stream)",
    )
    parser.add_argument(
        "--rust-paired-experts",
        action="store_true",
        help="Share an escape word between two lossless 64-value expert groups (implies --rust-experts)",
    )
    parser.add_argument(
        "--rust-vector-experts",
        action="store_true",
        help="Read paired expert weights with 128/64-bit loads (implies --rust-paired-experts)",
    )
    parser.add_argument(
        "--guard-edits",
        action="store_true",
        help="Stop a substitution once the target retains a matching value (implies --repeat-edits).",
    )
    parser.add_argument(
        "--repeat-edits",
        action="store_true",
        help="Suggest short substitutions observed in the confirmed answer (implies --prompt-lookup-127).",
    )
    parser.add_argument(
        "--rust-choice",
        action="store_true",
        help="Choose unmasked verification IDs from all 248320 BF16 scores with two CUDA Rust reductions.",
    )
    parser.add_argument(
        "--code-lookup",
        action="store_true",
        help="Propose prompt spans for edits, growing to 511 tokens only after long matches. Needs full vocabulary verification.",
    )
    parser.add_argument(
        "--prompt-lookup-127",
        action="store_true",
        help="For near-copy edits, try up to 127 prompt tokens after only a four-token match. Implies --prompt-lookup.",
    )
    parser.add_argument(
        "--prompt-lookup",
        action="store_true",
        help="Try up to 127 tokens from this request's prompt for edits. Use --rust-mtp7 or a Rust low-bit model with --mtp-wide --rust-draft. Implies --suffix-127.",
    )
    parser.add_argument(
        "--periodic-fields",
        action="store_true",
        help="Infer multi-record decimal cycles from this answer only and verify up to 127 proposals. Implies --suffix-127.",
    )
    parser.add_argument(
        "--suffix-127",
        action="store_true",
        help="After a full match of 31 or more proposals, try up to 127 decimal predictions. Implies --quad-suffix.",
    )
    parser.add_argument(
        "--quad-suffix",
        action="store_true",
        help="After a full 31-token match, allow 63 proposals in four linked tiles",
    )
    parser.add_argument(
        "--double-suffix",
        action="store_true",
        help="After a full match, verify up to 31 numeric proposals in two linked tiles",
    )
    parser.add_argument(
        "--series-suffix",
        action="store_true",
        help="Extend repeated decimal fields before trying --wide-suffix",
    )
    parser.add_argument(
        "--wide-suffix",
        action="store_true",
        help="Verify up to 15 tokens from repeated output spans (--rust-mtp7 or low-bit --mtp-wide --rust-draft, one request)",
    )
    parser.add_argument(
        "--reuse-suffix",
        action="store_true",
        help="Propose repeated output spans after a matching first MTP token (--mtp-wide or --rust-mtp7)",
    )
    parser.add_argument(
        "--rust-vector-attn",
        action="store_true",
        help="Read all lossless attention projections with 128/64-bit loads (implies --rust-attn-proj)",
    )
    parser.add_argument(
        "--rust-qkv",
        action="store_true",
        help="Keep exact linear-attention QKV projections in lossless CUDA Rust tiles",
    )
    parser.add_argument(
        "--rust-attn-proj",
        action="store_true",
        help="Use lossless Rust QKV, Z, sparse Q and both output projections (implies --rust-qkv)",
    )
    parser.add_argument(
        "--rust-striped-k",
        action="store_true",
        help="Write ranked K in CUDA Rust lane order for a single stream above capacity 2048",
    )
    parser.add_argument(
        "--short-residual",
        choices=("norm", "mixer", "both"),
        help="Fuse 79 grouped norms or 80 four-channel mixer tails on 1..8-row target graphs.",
    )
    parser.add_argument(
        "--rust-short-mixer",
        action="store_true",
        help="Use CUDA Rust for the 81 residual mixer pairs on 1..16-row decode graphs",
    )
    parser.add_argument(
        "--narrow-int8",
        action="store_true",
        help="Use BF16 operands for the 1..8-row CUDA Rust INT8 projections. Adds ten Q tables to one packed stream.",
    )
    parser.add_argument(
        "--rust-dual-attn",
        action="store_true",
        help="Pair output channels on selected verifier widths with --rust-int8 or --rust-int8-mtp7.",
    )
    parser.add_argument(
        "--rust-byte-attn",
        action="store_true",
        help="Project QKV + Z and outputs in lane order, without a second INT8 weight copy (one compressed stream, 1..8 positions)",
    )
    parser.add_argument(
        "--rust-int8",
        action="store_true",
        help="Use private 16-byte INT8 reads for QKV + Z and output projections for one compressed request",
    )
    parser.add_argument(
        "--delta-panels",
        action="store_true",
        help="Stage four key panels in CUDA Rust DeltaNet preparation (implies --inline-decay)",
    )
    parser.add_argument(
        "--inline-decay",
        action="store_true",
        help="Compute FP32 decay factors inside the CUDA Rust DeltaNet preparation kernel (implies --fused-delta-prepare)",
    )
    parser.add_argument(
        "--fused-delta-prepare",
        action="store_true",
        help="Fuse Gated DeltaNet normalization, projections and triangular solves for one prompt of 256 to 32768 tokens",
    )
    parser.add_argument(
        "--sparse-tail",
        action="store_true",
        help="Use the 16/32-row sparse suffix kernels after prefix reuse (requires --sparse-values and --reuse-prefix)",
    )
    parser.add_argument(
        "--qsa-prompt-tiles",
        choices=("bands", "pairs", "auto", "values8", "adaptive8"),
        help=(
            "Group 4 (bands) or 2 (pairs) prompt positions per CTA. "
            "Choose by length with auto or use the same split with ordered "
            "eight-key value panels (values8). adaptive8 switches these panels to "
            "pairs at 20480 tokens. Requires --grouped-query-prefill."
        ),
    )
    parser.add_argument(
        "--qsa-channel-blocks",
        action="store_true",
        help="Accumulate grouped QSA value channels in two passes during full prefill (requires --grouped-query-prefill)",
    )
    parser.add_argument(
        "--grouped-query-prefill",
        action="store_true",
        help="Reuse a QSA mask and K/V tile across eight heads during full prefill (requires --sparse-values)",
    )
    parser.add_argument(
        "--sparse-values",
        action="store_true",
        help="With --pipelined-qsa skip empty value panels and fully masked interior tiles",
    )
    parser.add_argument(
        "--pipelined-qsa",
        action="store_true",
        help="Try pipelined Rust attention on a single prompt of 2049 to 32768 tokens",
    )
    parser.add_argument(
        "--prompt-head-tiles",
        choices=("rows64", "panels64"),
        help="Use 64 input rows per prompt-head block. panels64 keeps an additional 320 MiB of transposed weights with --retain-prefill. Requires --prompt-heads.",
    )
    parser.add_argument(
        "--prompt-heads",
        action="store_true",
        help="Combine the 256 and 4 residual projections after a bit check at each new 6145..32768 token length. Requires --prompt-mixer.",
    )
    parser.add_argument(
        "--prompt-mixer",
        action="store_true",
        help="Join the gate projection with the residual mixer in CUDA Rust on 256..32768 token prompts. Requires a fresh single stream without prefill graphs.",
    )
    parser.add_argument(
        "--fused-residual",
        action="store_true",
        help="Join BF16 residual injection and the following RMSNorm on single-stream 256 to 32768 token prefills",
    )
    parser.add_argument(
        "--window-limit",
        type=int,
        choices=(8, 12, 16),
        default=0,
        help="Keep accepted DeltaNet updates across single-request verification graphs. Implies --rust-window. The watermark controls between-block rollover, not proposal length.",
    )
    parser.add_argument(
        "--rust-window",
        action="store_true",
        help="Try exact CUDA Rust DeltaNet records for deferred verification of 3-8 or 16 positions",
    )
    parser.add_argument(
        "--rust-scan",
        action="store_true",
        help="Try ordered CUDA Rust DeltaNet scans for single prompts of 256 to 32768 tokens",
    )
    parser.add_argument(
        "--delta-head-order",
        action="store_true",
        help="Schedule the 32 DeltaNet heads before the next value slice, preserving FP32 reduction order. Implies --rust-scan.",
    )
    parser.add_argument(
        "--rust-delta",
        action="store_true",
        help="Use vector loads for the DeltaNet A and B coefficients in the stream engine",
    )
    parser.add_argument(
        "--rust-ple",
        action="store_true",
        help="Share PLE lookup and dilated convolution across consecutive verification positions",
    )
    parser.add_argument(
        "--rust-gate-kv",
        action="store_true",
        help="Keep extra lossless CUDA Rust tiles for shared gates, routing and attention K/V during decode",
    )
    parser.add_argument(
        "--rust-draft",
        action="store_true",
        help="Use CUDA Rust W1A8 vocabulary search for MTP or DFlash2 proposals.",
    )
    parser.add_argument(
        "--dflash-bits",
        type=int,
        choices=(4, 8),
        help="Use CUDA Rust grouped integer projections for the DFlash2 proposal layers.",
    )
    parser.add_argument(
        "--rust-screen",
        action="store_true",
        help="Share the grouped W4 output index across 16 or 32 positions. Use with --screen-bits 4.",
    )
    parser.add_argument(
        "--native-head",
        action="store_true",
        help="Reuse the original affine W4 target codes for bounded greedy selection. Implies --screen-bits 4.",
    )
    parser.add_argument(
        "--screen-head",
        action="store_true",
        help="Greedy only. Screen the output head with conservative error bounds, then score all remaining rows in the original order.",
    )
    parser.add_argument(
        "--screen-bits",
        type=int,
        choices=(4, 5),
        help="Enable greedy screening. Use 4 for a grouped index for BF16 or packed affine W4 targets, or 5 for a BF16 target.",
    )
    parser.add_argument(
        "--prefill-graph",
        action="append",
        default=[],
        type=int,
        metavar="N",
        help="Prepare a reusable CUDA graph for exactly N input IDs, 13 through 2048. Repeat for other lengths. Single stream with lossless, cyclic, P4 or compatible mixed device expert jobs.",
    )
    parser.add_argument(
        "--retain-prefill",
        action="store_true",
        help="Keep 272 expanded BF16 projections for prompts. Uses 3,196,059,648 extra bytes.",
    )
    parser.add_argument(
        "--reuse-prefix",
        action="store_true",
        help=(
            "Keep expert and attention tensors for related serial prompts from "
            "one trusted caller. Requires the stream decoder and extra GPU memory."
        ),
    )
    parser.add_argument(
        "--delta-prefix-mib",
        type=int,
        help=(
            "Only the DeltaNet portion of --reuse-prefix, in MiB (default 6144). "
            "Zero disables it. Expert and QSA storage is additional."
        ),
    )
    parser.add_argument(
        "--reserve-gib",
        type=int,
        help="At startup, leave this many GiB out of the native CUDA allocator budget on a Linux GB10",
    )
    parser.add_argument(
        "--rust-mixed-decode",
        action="store_true",
        help="Use tuned W3/P4 gates and down projections for single-stream per-expert models",
    )
    parser.add_argument(
        "--w3-queue32",
        choices=W3_QUEUE32,
        help="Explicit ring-mid FIFO with 32 slots, eight prompts per prefill, "
        "32-row panels and CUDA Rust. Select planar experts, paired INT8 attention, both or base.",
    )
    parser.add_argument(
        "--qsa-long-first",
        action="store_true",
        help="Group paired KV heads and prioritize QSA lengths over 512 during 32-slot Rust replay.",
    )
    parser.add_argument(
        "--rust-group-qsa",
        action="store_true",
        help="Use CUDA Rust in --group-qsa after a one-time bitwise test.",
    )
    parser.add_argument(
        "--group-qsa",
        action="store_true",
        help="Group 32 single-token QSA queries with private 2048-position caches.",
    )
    parser.add_argument(
        "--row-norm",
        action="store_true",
        help="Fuse the residual update and following RMSNorm across 32 W3 slots.",
    )
    parser.add_argument(
        "--group-ple",
        action="store_true",
        help="Share rotary and lexical projections across 32 W3 slots, retaining independent histories.",
    )
    parser.add_argument(
        "--mixed-panel",
        action="store_true",
        help="Feed BF16 operands directly into FP32 FMA for --w3-queue32 paired or both",
    )
    parser.add_argument(
        "--column-fma",
        action="store_true",
        help="Use column-first FP16 products on W3 vector tiles. Costs 50 MiB per 32-slot graph.",
    )
    parser.add_argument(
        "--vector-tiles",
        action="store_true",
        help="Use four-warp W3 expert tiles with packed activations in --w3-queue32. Overrides its planar expert selection.",
    )
    parser.add_argument(
        "--pack-state-exponents",
        action="store_true",
        help="Compress eligible FP32 groups losslessly inside --vector-state.",
    )
    parser.add_argument(
        "--vector-state",
        action="store_true",
        help="Use the vector state layout in --w3-queue32 with --batch-state p8w16.",
    )
    parser.add_argument(
        "--rust-vocab32",
        action="store_true",
        help="Share W4 vocabulary weights across all 32 rows of --w3-queue32.",
    )
    parser.add_argument(
        "--batch-state",
        choices=tuple(STATE_POLICIES),
        help="Optional DeltaNet state writes for --w3-queue32. p2w8 means period two and eight warps.",
    )
    parser.add_argument(
        "--w3-batch128",
        choices=("base", "fused", "grouped", "interleaved", "striped", "quad"),
        help="Capture 128 synchronous cyclic W3 requests with full vocabulary. Fused adds mixed attention projections, grouped PLE and the residual RMSNorm. Grouped also enables Rust QSA panels and lossless exponent packing. Interleaved combines projections across four 32-slot panels. Striped also splits each DeltaNet state into four 32-column blocks. Quad uses four output channels per half warp on the interleaved path. A partial final group uses ordinary decoding.",
    )
    parser.add_argument(
        "--w3-narrow",
        action="store_true",
        help="Pack W3 columns once for 2..8-position MTP graphs. Requires --rust-w3 and --mtp-wide or --rust-int8-mtp7. Costs 50 MiB shared with linked column experts.",
    )
    parser.add_argument(
        "--w3-gate",
        choices=tuple(
            m + str(w) for m in ("serial", "shared", "twin") for w in (2, 4, 8)
        ),
        help="Opt into CUDA Rust W3 projection and BF16 SiLU fusion on narrow MTP verifiers. Suffix selects warps per block. Requires --w3-narrow.",
    )
    parser.add_argument(
        "--w3-single-down",
        action="store_true",
        help="Use CUDA Rust for the W3 down projection of a singleton expert during grouped prefill with --w3-join.",
    )
    parser.add_argument(
        "--w3-chunk",
        action="store_true",
        help="With --w3-join, batch independent DeltaNet states for 8 or 16 fresh prompts, all of length 33..64 or all 65..128. Other lengths retain the --w3-join behavior.",
    )
    parser.add_argument(
        "--w3-join",
        type=int,
        choices=(8, 16),
        help="For W3 queue32 or batch128, share fresh prefill projections with a split output reduction. Use 2..16 prompts of 33..128 tokens, otherwise keep ordinary grouped prefill.",
    )
    parser.add_argument(
        "--bf16-join",
        type=int,
        choices=(8, 16),
        help="For --bf16-batch128, share large prefill matrices for groups of up to 8 or 16 fresh 33..512-token prompts. At most 2048 total rows. Partial final batches keep ordinary prefill projections.",
    )
    parser.add_argument(
        "--bf16-batch128",
        action="store_true",
        help="Preserve BF16 scores with a 32-row Rust vocabulary and 8-step DeltaNet state on full synchronous batches of 128. Partial groups use ordinary decoding. This preset defaults to --reserve-gib 20. Use --mapped-grams to reduce resident memory on a shared GB10.",
    )
    parser.add_argument(
        "--linked-mixed",
        action="store_true",
        help="Use BF16 operands with FP32 accumulation in paired 32-row INT8 attention projections during single-stream MTP verification.",
    )
    parser.add_argument(
        "--linked-bf16",
        action="store_true",
        help="Share the lossless QKV+Z, Q and output projections across 128 verified positions.",
    )
    parser.add_argument(
        "--linked-vocab128",
        action="store_true",
        help="Use one full W4 or lossless vocabulary grid in 128-position verification. Implies --linked-vocab32.",
    )
    parser.add_argument(
        "--linked-vocab32",
        action="store_true",
        help="Project the complete W4 or lossless vocabulary in groups of 32 adjacent positions. Disables the default --rust-mtp7 shortlist.",
    )
    parser.add_argument(
        "--linked-shared",
        action="store_true",
        help="Group shared expert and router projections across linked verification positions.",
    )
    parser.add_argument(
        "--linked-experts",
        choices=("compact", "vector", "column", "reuse"),
        help="Compact linked 64/128-row expert jobs. Vector, column and reuse also vectorize 32+ rows on cyclic W3. Reuse visits two up-projection tiles per block at width 128.",
    )
    parser.add_argument(
        "--compact-qsa",
        action="store_true",
        help="Gather active four-key groups and transpose Q and K in registers for ordinary 16K/32K verifier caches. Short paired graphs take precedence.",
    )
    parser.add_argument(
        "--expert-64",
        action="store_true",
        help="Group up to 64 routes per expert job for wide unpaired BF16 or W3 verification (implies --expert-major)",
    )
    parser.add_argument(
        "--expert-major",
        action="store_true",
        help="Group adjacent verifier jobs by expert ID, preserving original route slots and reduction order. Requires a wide Spark verifier.",
    )
    parser.add_argument(
        "--prompt-rows",
        type=int,
        choices=(64, 96, 128),
        help="Use this many rows per long CUDA Rust expert job on fresh prompts of at least 8192 tokens with --spark w3 or --spark bf16 --bf16-prefill staged. 64 keeps the original plan.",
    )
    parser.add_argument(
        "--prompt-routes",
        action="store_true",
        help="Build all six expert queues and the route permutation on the GPU for 13 to 2048 prompt tokens. Requires --spark w3 or staged --spark bf16.",
    )
    parser.add_argument(
        "--prepare-vocab",
        action="store_true",
        help="Decode the Spark vocabulary weights once for 128-row projections. Retains 970 MiB, preserving the compact path for shorter batches.",
    )
    parser.add_argument(
        "--prepare-int8",
        action="store_true",
        help="For W3 Spark, restore the 110 INT8 attention matrices once for 128-row verifier projections. Keeps 2400 MiB extra until the decoder closes.",
    )
    parser.add_argument(
        "--bf16-panel",
        choices=("standard", "compact", "prepared"),
        default="standard",
        help="With --spark bf16, share activations across eight output channels in the 128-position verifier. Compact reads the existing lossless tiles. Prepared retains an extra 2.344 GiB.",
    )
    parser.add_argument(
        "--bf16-tile-vectors",
        action="store_true",
        help="Read four pairs of BF16 activations per lane in the wide verifier. Requires --spark bf16 and implies --ranked-jobs.",
    )
    parser.add_argument(
        "--ranked-jobs",
        action="store_true",
        help="Build the stable compact expert schedule directly at 256, 512 and 1024 positions. Requires --spark with a wide verifier.",
    )
    parser.add_argument(
        "--fast-preflight",
        action="store_true",
        help="Warm direct graphs once and check all accumulated failures before advancing each synthetic prefix. Requires --linked-commit and --device-preflight.",
    )
    parser.add_argument(
        "--device-preflight",
        action="store_true",
        help="Check logit, cache and position bits with CUDA Rust. Includes --share-preflight.",
    )
    parser.add_argument(
        "--share-preflight",
        action="store_true",
        help="Share a single synthetic reference across unscreened wide graphs. Includes --reuse-preflight. Retains one temporary snapshot per graph.",
    )
    parser.add_argument(
        "--reuse-preflight",
        action="store_true",
        help="Reuse an exact synthetic snapshot across wide rollback checks. Requires --linked-qsa with a full target head.",
    )
    parser.add_argument(
        "--linked-qsa",
        action="store_true",
        help="Capture a second 32/64/128-row graph that shares K and V across adjacent queries through position 6144.",
    )
    parser.add_argument(
        "--cycle-width",
        choices=(128, 256, 512, 1024),
        type=int,
        default=None,
        help="Maximum verifier rows for --periodic-fields. 256 and above use full-vocabulary 32K BF16 or W3 column verification. For 512 or 1024 select --qsa-fixed. At 1024 use --device-preflight --compact-draft-graphs.",
    )
    parser.add_argument(
        "--qsa-fixed",
        type=int,
        choices=(4, 8),
        help="Capture only one compact QSA graph per verification width of 128 or more. Keep short paired paths at 32/64.",
    )
    parser.add_argument(
        "--qsa-bands",
        action="store_true",
        help="Choose 16/8/4/2 query rows by prefix length for 128-row verification at capacity 32768. Includes --linked-qsa and --compact-qsa.",
    )
    parser.add_argument(
        "--linked-rows",
        choices=("rope", "fused"),
        help="Batch text rotary positions at widths 32/64/128. fused also joins residuals and normalizes in one CUDA Rust pass. Requires --rust-mixer.",
    )
    parser.add_argument(
        "--linked-state",
        action="store_true",
        help="Pass the private FP32 state between adjacent 16-position verification tiles. Enables --rust-window.",
    )
    parser.add_argument(
        "--linked-layout",
        choices=["interleaved", "quad"],
        help="Group all 128 causal positions for attention projections. Uses mixed 32-row panels for smaller widths.",
    )
    parser.add_argument(
        "--spark",
        choices=("bf16", "w3"),
        help="Single-stream 32K GB10 MTP7 with all target logits. bf16 preserves original weights. w3 uses ring-mid and changes outputs. Use --cached PATH for a trusted local W3 file.",
    )
    parser.add_argument(
        "--spark-1024",
        choices=("bf16", "w3"),
        help="Single-stream Spark with up to 1024 verified positions. Uses the original BF16 model or a lossy ring-mid W3 model. Long repetitive outputs benefit most.",
    )
    parser.add_argument(
        "--spark-long",
        choices=("bf16", "w3"),
        help="Spark 1024 verifier with long prompt kernels. bf16 uses the original model with staged experts. w3 changes weights and can change answers. Optional --prompt-head-tiles chooses a 64-row projection.",
    )
    args = parser.parse_intermixed_args()
    if args.spark_long is not None:
        from spark_profile import long_prompt

        long_prompt(parser, args)
    if args.spark_1024 is not None:
        from spark_profile import wide

        wide(parser, args)
    elif args.cycle_width is None:
        args.cycle_width = 128
    if args.count_hint and args.spark is None:
        parser.error("--count-hint requires --spark bf16 or w3")
    if args.compact_draft_graphs and args.spark is None:
        parser.error("--compact-draft-graphs requires --spark bf16 or w3")
    if args.prepare_vocab and args.spark is None:
        parser.error("--prepare-vocab requires --spark or --spark-1024")
    if args.prepare_int8 and args.spark != "w3":
        parser.error("--prepare-int8 requires --spark w3 or --spark-1024 w3")
    if args.bf16_panel != "standard" and args.spark != "bf16":
        parser.error("--bf16-panel requires --spark bf16 or --spark-1024 bf16")
    if args.bf16_tile_vectors:
        if args.spark != "bf16" or args.cycle_width < 256:
            parser.error(
                "--bf16-tile-vectors requires --spark bf16 and a cycle width of 256 or more"
            )
        args.ranked_jobs = True
    if args.expert_64:
        if args.spark is None or args.cycle_width < 256:
            parser.error(
                "--expert-64 requires --spark bf16 or w3 and a cycle width of 256 or more"
            )
        args.expert_major = True
    if args.expert_major and (
        args.ranked_jobs or args.spark is None or args.cycle_width < 256
    ):
        parser.error(
            "--expert-major requires a wide Spark verifier without --ranked-jobs"
        )
    if args.ranked_jobs and (args.spark is None or args.cycle_width < 256):
        parser.error("--ranked-jobs requires --spark and a cycle width of 256 or more")
    if args.fast_preflight and not (args.linked_commit and args.device_preflight):
        parser.error("--fast-preflight requires --linked-commit and --device-preflight")
    if args.linked_commit and (args.spark is None or not args.device_preflight):
        parser.error("--linked-commit requires --spark and --device-preflight")
    if args.bf16_prefill and args.spark != "bf16":
        parser.error("--bf16-prefill requires --spark bf16 or --spark-1024 bf16")
    if args.linked_ple and args.spark is None:
        parser.error("--linked-ple requires single-request --spark bf16 or w3")
    if not (
        args.spark == "w3" or (args.spark == "bf16" and args.bf16_prefill == "staged")
    ):
        for option, value in (
            ("--prompt-rows", args.prompt_rows),
            ("--prompt-routes", args.prompt_routes),
        ):
            if value:
                parser.error(
                    f"{option} requires --spark w3 or --spark bf16 --bf16-prefill staged"
                )
    if args.spark is not None:
        from spark_profile import expand

        args = expand(parser, args)
    if args.prompt_ids and args.thinking:
        parser.error("--prompt-ids skips templating and cannot use --thinking")
    if args.delta_head_order:
        args.rust_scan = True
    if args.delta_panels:
        args.inline_decay = True
    if args.inline_decay:
        args.fused_delta_prepare = True
    if args.prompt_head_tiles and not args.prompt_heads:
        parser.error("--prompt-head-tiles requires --prompt-heads")
    if args.prompt_heads and not args.prompt_mixer:
        parser.error("--prompt-heads requires --prompt-mixer")
    if args.prompt_routes and any(not 13 <= n <= 2048 for n in args.prefill_graph):
        parser.error("--prompt-routes accepts --prefill-graph for 13..2048 tokens")
    if args.prompt_mixer and (
        args.engine == "classic"
        or args.batch_size not in (None, 1)
        or (args.prefill_graph and not args.prompt_routes)
        or args.reuse_prefix
        or args.bf16_batch128
        or args.w3_queue32
        or args.w3_batch128
    ):
        parser.error(
            "--prompt-mixer requires a fresh single stream without prefill graphs"
        )
    if args.fused_gate_prefill:
        if (args.prefill_graph and not args.prompt_routes) or args.reuse_prefix:
            parser.error(
                "--fused-gate-prefill requires fresh prompts outside prefill graphs"
            )
        args.staged_prefill = True
    if args.staged_prefill:
        if (
            args.engine == "classic"
            or args.batch_size not in (None, 1)
            or args.rust_cyclic
            or args.rust_h16
            or args.h16_shared
            or args.h16_table
            or args.w3_batch128
            or args.w3_queue32
            or args.bf16_batch128
            or not (args.cached or args.profile in ("ring-mid", "refit-w3"))
        ):
            parser.error(
                "--staged-prefill requires one stream with ring-mid, refit-w3 or a matching W3 cache"
            )
        args.rust_w3 = True
    try:
        queue_preset(args)
    except ValueError as exc:
        parser.error(str(exc))
    if args.dflux is not None:
        if (
            args.dflash_bits is not None
            or args.dflash_depth is not None
            or args.capacity not in (None, 2048)
            or args.batch_size != 1
            or args.engine == "classic"
        ):
            parser.error(
                "--dflux requires a single stream, 2048 positions and no DFlash2 options"
            )
        # Reuse the parallel draft guards, including prompt budget and MTP conflicts.
        args.dflash = args.dflux
        args.dflash_bits = args.dflux_bits
        args.rust_draft = args.adaptive = True
    elif args.dflux_bits is not None:
        parser.error("--dflux-bits requires --dflux DIR")
    elif args.dflux_compact_kv:
        parser.error("--dflux-compact-kv requires --dflux DIR")
    elif args.dflux_shared_graph:
        parser.error("--dflux-shared-graph requires --dflux DIR")
    elif args.dflux_cost is not None:
        parser.error("--dflux-cost requires --dflux DIR")
    if args.rust_trellis_fit and (args.cached or args.profile not in TRELLIS_FIT):
        parser.error(
            "Use --rust-trellis-fit to convert one of " + ", ".join(sorted(TRELLIS_FIT))
        )
    if args.rust_expert_fit and (
        args.cached or args.profile not in ("expert4", "expert35")
    ):
        parser.error(
            "Use --rust-expert-fit to build expert4 or expert35 from the original checkpoint"
        )
    if args.rust_mixed_decode and (
        args.engine == "classic"
        or args.batch_size != 1
        or not (args.cached or args.profile in ("expert4", "expert35"))
    ):
        parser.error(
            "Use --rust-mixed-decode with one expert4, expert35 or mixed cache stream"
        )
    if args.reserve_gib is not None and args.reserve_gib <= 0:
        parser.error("Pass a positive integer to --reserve-gib")
    if args.mtp == "rust32k":
        if (
            args.cached is not None
            or args.profile not in (None, "lossless-plus")
            or args.engine == "classic"
            or args.batch_size != 1
            or args.capacity not in (None, 32768)
            or args.expert_tile not in (None, 32)
            or args.attn_tile not in (None, 32)
        ):
            parser.error(
                "--rust-32k uses one lossless-plus stream, --capacity 32768, "
                "--expert-tile 32 and --attn-tile 32"
            )
        args.profile = "lossless-plus"
        args.capacity = 32768
        args.expert_tile = args.attn_tile = 32
        args.mtp = "rust7"
        args.rust_pack = args.rust_attn_proj = args.rust_screen = True
        args.rust_mixer = args.suffix_127 = True
        args.rust_scan = args.fused_delta_prepare = args.fused_residual = True
        args.pipelined_qsa = args.sparse_values = True
    else:
        args.capacity = args.capacity or 2048
        args.expert_tile = args.expert_tile or 8
        args.attn_tile = args.attn_tile or 16
    if args.qsa_prompt_tiles:
        if not args.grouped_query_prefill:
            parser.error("--qsa-prompt-tiles requires --grouped-query-prefill")
        if args.qsa_channel_blocks:
            parser.error("Choose --qsa-prompt-tiles or --qsa-channel-blocks")
    if args.qsa_channel_blocks and not args.grouped_query_prefill:
        parser.error("--qsa-channel-blocks requires --grouped-query-prefill")
    if args.grouped_query_prefill and not args.sparse_values:
        parser.error("--grouped-query-prefill requires --sparse-values")
    if args.sparse_tail and not (
        args.reuse_prefix and args.sparse_values and args.pipelined_qsa
    ):
        parser.error(
            "--sparse-tail requires --reuse-prefix --pipelined-qsa --sparse-values"
        )
    if args.ahead_grams and not (
        args.engine != "classic"
        and args.batch_size == 1
        and args.profile == "lossless-plus"
        and args.rust_ple
        and args.mapped_grams
        and args.mtp == "rust7"
        and not args.dflash
    ):
        parser.error(
            "Use --ahead-grams with --spark bf16 or a single --rust-mtp7 --mapped-grams --rust-ple worker"
        )
    if args.graph_grams and not args.mapped_grams:
        parser.error("--graph-grams requires --mapped-grams")
    if args.prefetch_grams and not args.mapped_grams:
        parser.error("--prefetch-grams requires --mapped-grams")
    if args.pinned_experts and not args.mapped_pack:
        parser.error("--pinned-experts requires --mapped-pack")
    if args.expert_pages and not args.mapped_pack:
        parser.error("--expert-pages requires --mapped-pack")
    args.rust_pack = args.rust_pack or args.mapped_pack
    if (args.rust_pack or args.direct_read or args.mapped_grams) and (
        args.cached or args.profile != "lossless-plus"
    ):
        parser.error(
            "--rust-pack, --direct-read, --mapped-pack and --mapped-grams require --profile lossless-plus"
        )
    if args.linked_layout:
        args.linked_mixed = True
    linked_lossless = args.mtp == "rust7" and args.profile == "lossless-plus"
    linked_int8 = args.mtp == "int8-7"
    if args.linked_vocab128:
        args.linked_vocab32 = True
    if args.linked_mixed and args.mtp != "int8-7":
        parser.error("--linked-mixed needs --rust-int8-mtp7")
    if args.linked_vocab32 and args.mtp not in ("int8-7", "rust7"):
        parser.error("--linked-vocab32 needs --rust-int8-mtp7 or --rust-mtp7")
    if args.linked_vocab32 and (
        args.screen_head
        or args.screen_bits is not None
        or args.rust_screen
        or args.native_head
    ):
        parser.error("--linked-vocab32 needs a full head without screening options")
    if args.mtp == "int8-7":
        if (
            not _packed_request(args)
            or args.profile == "lossless-plus"
            or args.batch_size != 1
            or args.engine == "classic"
            or args.screen_head
            or args.screen_bits is not None
            or getattr(args, "rust_byte_attn", False)
            or args.mtp_bits not in (None, [8, 4])
        ):
            parser.error(
                "--rust-int8-mtp7 requires one packed stream, an explicit low-bit "
                "profile such as channel4 or a matching private cache, --mtp-bits 8 4 "
                "and no screen head"
            )
        args.mtp = "wide"
        args.mtp_bits = [8, 4]
        args.rust_draft = args.retain_prefill = True
        args.rust_int8 = args.rust_delta = args.rust_ple = True
    if args.window_limit:
        if (
            args.batch_size != 1
            or args.engine == "classic"
            or not (args.mtp or args.dflash)
        ):
            parser.error(
                "--window-limit needs single-request draft verification on the stream engine"
            )
        args.rust_window = True
    if args.narrow_int8 and (
        not args.rust_int8
        or args.rust_dual_attn
        or args.rust_byte_attn
        or args.batch_size != 1
        or args.profile == "lossless-plus"
        or args.engine == "classic"
        or not _packed_request(args)
    ):
        parser.error(
            "--narrow-int8 needs one packed stream with --rust-int8 or --rust-int8-mtp7 and no competing attention layout"
        )
    if args.rust_dual_attn and (
        not args.rust_int8
        or args.rust_byte_attn
        or args.batch_size != 1
        or args.profile == "lossless-plus"
        or args.engine == "classic"
        or not _packed_request(args)
    ):
        parser.error(
            "--rust-dual-attn requires one packed INT8 stream with --rust-int8 or --rust-int8-mtp7"
        )
    if args.rust_vector_experts:
        args.rust_paired_experts = True
    if args.rust_vector_attn:
        args.rust_attn_proj = True
    if args.rust_paired_experts:
        args.rust_experts = True
    if args.guard_edits:
        args.repeat_edits = True
    if args.repeat_edits:
        args.prompt_lookup_127 = True
    if args.code_lookup:
        if args.prompt_lookup_127:
            parser.error(
                "--code-lookup cannot combine with wide or substitution lookup"
            )
        args.prompt_lookup = True
    if args.prompt_lookup_127:
        args.prompt_lookup = True
    if args.prompt_lookup or args.periodic_fields:
        args.suffix_127 = True
    if args.suffix_127:
        args.quad_suffix = True
    if args.quad_suffix:
        args.double_suffix = True
    if args.double_suffix:
        args.series_suffix = True
    if args.series_suffix:
        args.wide_suffix = True
    if args.w3_gate and not args.w3_narrow:
        parser.error("--w3-gate requires --w3-narrow")
    if args.w3_narrow and not (
        args.rust_w3
        and args.mtp == "wide"
        and args.batch_size == 1
        and args.engine != "classic"
        and not args.dflash
        and (args.cached or args.profile in ("ring-mid", "refit-w3"))
    ):
        parser.error(
            "--w3-narrow needs one cyclic W3 stream with --rust-w3 and --mtp-wide or --rust-int8-mtp7"
        )
    if args.linked_experts and (
        args.expert_tile != 32
        or not args.double_suffix
        or (args.linked_experts == "compact" and not args.quad_suffix)
        or (args.linked_experts != "compact" and not args.rust_w3)
    ):
        parser.error(
            "--linked-experts needs --expert-tile 32 and --double-suffix. Use --quad-suffix for compact and --rust-w3 for vector, column or reuse."
        )
    if args.device_preflight:
        args.share_preflight = True
    if args.share_preflight:
        args.reuse_preflight = True
    if args.qsa_fixed is not None and args.qsa_bands:
        parser.error("Choose --qsa-fixed or --qsa-bands")
    if args.cycle_width >= 512 and args.qsa_fixed is None:
        parser.error("Use --qsa-fixed 4 or 8 to bound memory at 512 or 1024 positions")
    if args.cycle_width == 1024 and not (
        args.device_preflight and args.compact_draft_graphs
    ):
        parser.error(
            "Use --device-preflight and --compact-draft-graphs for 1024 positions"
        )
    if args.cycle_width >= 256 and not (
        args.periodic_fields
        and args.linked_shared
        and args.linked_rows == "fused"
        and args.linked_state
        and args.linked_vocab128
        and (args.qsa_bands or args.qsa_fixed is not None)
        and args.reuse_preflight
        and args.expert_tile == args.attn_tile == 32
        and args.rust_mixer
        and args.rust_shortlist
        and (
            (linked_lossless and args.linked_bf16 and not args.linked_experts)
            or (
                linked_int8
                and args.linked_layout == "quad"
                and args.linked_experts == "column"
            )
        )
    ):
        parser.error(
            "Extended --cycle-width needs the --spark bf16 or w3 settings with --linked-shared --linked-rows fused --reuse-preflight and --qsa-fixed or --qsa-bands"
        )
    if args.qsa_bands or args.qsa_fixed is not None:
        if not (args.suffix_127 and args.capacity == 32768):
            parser.error(
                "--qsa-bands or --qsa-fixed requires 128-row verification and --capacity 32768"
            )
        args.compact_qsa = args.linked_qsa = True
    if args.compact_qsa and not (
        args.engine != "classic"
        and args.capacity in (16384, 32768)
        and not args.rust_striped_k
        and args.batch_size == 1
        and (args.mtp or args.dflash)
    ):
        parser.error(
            "--compact-qsa needs a 16K/32K single verification stream without --rust-striped-k"
        )
    if args.reuse_preflight and (
        not args.linked_qsa
        or args.screen_head
        or args.rust_screen
        or args.screen_bits is not None
    ):
        parser.error(
            "--reuse-preflight requires --linked-qsa with full vocabulary verification"
        )
    if args.linked_qsa and (
        not args.double_suffix or args.capacity <= 2048 or args.rust_striped_k
    ):
        parser.error(
            "--linked-qsa requires --double-suffix and a ranked cache with unstriped keys"
        )
    if args.linked_rows and not (args.double_suffix and args.rust_mixer):
        parser.error("--linked-rows needs --rust-mixer and at least --double-suffix")
    if args.linked_state:
        if not args.double_suffix:
            parser.error("--linked-state needs at least --double-suffix")
        args.rust_window = True
    if args.linked_vocab128 and not (
        (linked_lossless or linked_int8) and args.suffix_127
    ):
        parser.error(
            "--linked-vocab128 needs --suffix-127 or --periodic-fields, with --rust-int8-mtp7 or --rust-mtp7 --profile lossless-plus"
        )
    if args.linked_bf16 and (
        not args.suffix_127
        or args.attn_tile != 32
        or args.mtp != "rust7"
        or not args.rust_attn_proj
        or args.profile != "lossless-plus"
    ):
        parser.error(
            "--linked-bf16 needs --rust-mtp7 --profile lossless-plus --rust-attn-proj --attn-tile 32 and --suffix-127 or --periodic-fields"
        )
    if args.linked_layout and not args.suffix_127:
        parser.error("--linked-layout needs --periodic-fields or --suffix-127")
    if args.linked_mixed and args.attn_tile != 32:
        parser.error("--linked-mixed needs --attn-tile 32")
    if (args.linked_mixed or args.linked_vocab32) and not args.double_suffix:
        parser.error(
            "Use linked projections with --periodic-fields or at least --double-suffix"
        )
    if args.wide_suffix:
        packed = (
            _packed_request(args)
            and args.mtp == "wide"
            and args.rust_draft
            and args.engine != "classic"
            and (args.expert_tile == 8 or args.double_suffix)
        )
        if (args.mtp != "rust7" and not packed) or not _suffix_capacity(args.capacity):
            parser.error(
                "--wide-suffix requires --rust-mtp7 or a Rust low-bit model with --mtp-wide --rust-draft"
            )
        args.reuse_suffix = True
    if args.mtp == "rust7":
        if args.mtp_bits is not None and tuple(args.mtp_bits) != (8, 4):
            parser.error("--rust-mtp7 uses --mtp-bits 8 4")
        if args.screen_bits not in (None, 4):
            parser.error("--rust-mtp7 uses --screen-bits 4")
        args.mtp = "wide"
        args.rust_draft = True
        args.mtp_bits = [8, 4]
        args.rust_experts = True
        args.rust_qkv = True
        args.rust_gate_kv = True
        args.screen_bits = None if args.linked_vocab32 else 4
        args.retain_prefill = True
    if args.native_head:
        if (
            args.screen_bits not in (None, 4)
            or args.rust_screen
            or not _packed_request(args)
        ):
            parser.error(
                "--native-head requires a packed W4 head, without --rust-screen or a W5 index"
            )
        args.screen_bits = 4
    if args.screen_bits is not None:
        args.screen_head = True
    elif args.screen_head:
        args.screen_bits = 5
    if args.rust_choice and (
        args.engine == "classic"
        or args.mtp != "wide"
        or not args.rust_draft
        or args.batch_size != 1
        or args.screen_head
        or args.rust_screen
        or args.screen_bits is not None
    ):
        parser.error(
            "--rust-choice needs a single Rust MTP7 stream and a full target vocabulary"
        )
    if args.code_lookup and (
        args.screen_head or args.rust_screen or args.screen_bits is not None
    ):
        parser.error("--code-lookup requires a full target vocabulary")
    if args.linked_shared and not (args.rust_gate_kv and args.double_suffix):
        parser.error("--linked-shared requires --rust-gate-kv and --double-suffix")
    try:
        grouped_conditions(args)
        _mtp_thresholds(args)
    except ValueError as e:
        parser.error(str(e))
    if args.reuse_suffix and args.mtp != "wide":
        parser.error("--reuse-suffix requires --mtp-wide or --rust-mtp7")
    if args.rust_draft and not (args.mtp or args.dflash):
        parser.error("--rust-draft requires --mtp, --mtp-auto, --mtp-wide or --dflash")
    if args.dflash_bits is not None and not args.dflash:
        parser.error("--dflash-bits requires --dflash DIR")
    if args.rust_shortlist and not (
        args.mtp in ("auto", "wide") and args.rust_draft and not args.dflash
    ):
        parser.error("--rust-shortlist requires adaptive Rust MTP")
    if args.draft_ko_prefix is not None and not (
        args.dflux is not None
        or (args.mtp in ("auto", "wide") and args.rust_draft and not args.dflash)
    ):
        parser.error("--draft-ko-prefix requires DFlux or adaptive Rust MTP")
    if args.draft_tiers and not (
        args.mtp == "wide" and args.rust_shortlist and args.draft_ko_prefix == 65536
    ):
        parser.error(
            "--draft-tiers requires Rust MTP7, --rust-shortlist and --draft-ko-prefix 65536"
        )
    if args.mtp_bits and not (args.mtp and args.rust_draft and args.dflash is None):
        parser.error(
            "Use --mtp-bits with --rust-draft and one of --mtp, --mtp-auto or --mtp-wide"
        )
    if args.adaptive and (args.dflash is None or args.dflash_depth not in (None, 7)):
        parser.error("Use --adaptive only with --dflash and depth 7")
    if args.dflash_depth is not None and args.dflash is None:
        parser.error("--dflash-depth requires --dflash DIR")
    if args.capacity > 2048 and args.engine == "classic":
        parser.error("Use --engine stream or auto for long prompts")
    if args.engine == "classic" and (args.mtp or args.dflash):
        parser.error("Use --engine stream or auto for proposals")
    if args.profile is None and args.cached is None:
        args.profile = "lossless-plus"
    if args.rust_cyclic and (
        args.engine == "classic"
        or args.rust_w3
        or args.rust_h16
        or args.h16_table
        or args.h16_shared
        or not (args.cached or args.profile in ("ring-fit3", "cyclic-fit3"))
    ):
        parser.error(
            "--rust-cyclic requires stream decoding with ring-fit3, cyclic-fit3 or an uncorrected cyclic W2/W3 cache"
        )
    if args.rust_w3 and (
        args.engine == "classic"
        or not (
            args.cached
            or args.profile in ("ring-mid", "refit-w3")
            or args.profile in PARTIAL
        )
    ):
        parser.error(
            "--rust-w3 requires stream decoding with ring-mid, refit-w3, a partial H16 model or a matching cache"
        )
    if args.h16_shared and args.h16_table:
        parser.error("Choose --h16-shared or --h16-table")
    args.rust_h16 = args.rust_h16 or args.h16_table or args.h16_shared
    if args.rust_h16 and not (
        args.profile in ("parity-h16", "polish-h16")
        or args.profile in PARTIAL
        or args.cached
    ):
        parser.error("--rust-h16 requires a W3 H16 profile or cache")
    if args.rust_attn_proj:
        args.rust_qkv = True
    if (args.rust_experts or args.rust_qkv) and (
        args.engine == "classic" or args.profile != "lossless-plus"
    ):
        parser.error("Use Rust QKV and experts with the lossless-plus stream decoder")
    if args.rust_gate_kv and (
        args.engine == "classic"
        or not (args.profile == "lossless-plus" or args.rust_w3)
    ):
        parser.error("Use --rust-gate-kv with a lossless-plus or --rust-w3 stream")
    if args.screen_head and (
        args.engine == "classic"
        or not (
            args.profile == "lossless-plus"
            or (args.screen_bits == 4 and _packed_request(args))
        )
    ):
        parser.error(
            "Use the stream decoder with lossless-plus, or --screen-bits 4 with an affine W4 head"
        )
    if args.signed_panel and (
        (args.profile not in SIGNS and not args.cached)
        or args.mtp != "wide"
        or not args.rust_int8
        or args.double_suffix
        or (16 in args.signed_panel and not args.wide_suffix)
        or len(args.signed_panel) != len(set(args.signed_panel))
    ):
        parser.error(
            "Choose distinct --signed-panel widths for signed INT8 MTP7. Width 16 requires --wide-suffix"
        )
    if args.rust_embeddings and args.profile == "lossless-plus":
        parser.error("--rust-embeddings requires a W3 PLE table")
    if args.save_cache and (args.profile == "lossless-plus" or args.cached):
        parser.error("--save-cache requires a fresh low-bit conversion")
    if args.save_cache and (
        args.save_cache.exists() or args.save_cache.suffix != ".safetensors"
    ):
        parser.error("--save-cache needs an unused .safetensors path")
    try:
        prefix_budget = prefix_session.validate(args, _packed_request(args))
    except ValueError as exc:
        parser.error(str(exc))
    if prefix_budget:
        args.rust_scan = True
    if not 1 <= args.max_new_tokens <= args.capacity:
        parser.error(f"Use 1..{args.capacity} output tokens")
    prompts = args.prompts or [sys.stdin.read()]
    if args.refill and len(prompts) < args.batch_size:
        parser.error("Supply at least --batch-size prompts for --refill")
    if any(not p.strip() for p in prompts):
        parser.error("Provide at least one nonempty prompt")
    if args.profile != "lossless-plus":
        print(
            "Lossy weights. Answers can differ from the original BF16 model.",
            file=sys.stderr,
        )
    budget = None
    if args.reserve_gib is not None:
        try:
            budget = gb10_memory.apply(torch.cuda, args.reserve_gib)
        except (ValueError, RuntimeError, OSError) as exc:
            parser.error(f"Cannot establish GB10 budget: {exc}")
        print(
            "GB10 CUDA allocator", json.dumps(budget, sort_keys=True), file=sys.stderr
        )
    torch.set_num_threads(4)
    torch.manual_seed(741)
    tok = AutoTokenizer.from_pretrained(
        args.root / "tokenizer-compat", local_files_only=True
    )
    if args.prompt_ids:
        try:
            rows = [parse_prompt_ids(text, args.capacity) for text in prompts]
        except ValueError as exc:
            parser.error(str(exc))
        inputs = [torch.tensor([t], dtype=torch.long, device="cuda") for t in rows]
    else:
        inputs = [encode(tok, prompt, args.thinking) for prompt in prompts]
    for ids in inputs:
        if ids.size(1) + args.max_new_tokens - 1 > args.capacity:
            parser.error(
                f"Prompt has {ids.size(1)} tokens. Need input + output - 1 <= {args.capacity}."
            )
    if args.reuse_prefix:
        try:
            prefix_session.check_lengths([x.size(1) for x in inputs])
        except ValueError as exc:
            parser.error(str(exc))
    api = loader("gb10-qwen4-lowbit")
    attn = loader("gb10-qwen4-attention")
    rms = loader("gb10-rmsnorm-gated")
    model = prepare(api, args)
    signed_profile = getattr(model, "_gb10_signed", None)
    if args.signed_panel and signed_profile not in SIGNS:
        parser.error("--signed-panel requires a sign31 or walsh84 cache")
    if signed_profile is not None:
        _signed_request(args)
        # Match the signed-table verifier for both fresh conversions and caches.
        if args.rust_int8:
            args.rust_gate_kv = True
    if args.rust_embeddings:
        api.compact_embeddings_(model)
    configuration = options(api, model, args, loader=loader)
    args.rust_h16 = args.rust_h16 or (
        residual_plan(model) == "h16" and configuration["accelerated"]
    )
    configuration["screen_head"] = args.screen_head
    configuration["screen_bits"] = args.screen_bits or 5
    if args.native_head:
        configuration["native_head"] = True
    configuration["retain_prefill"] = args.retain_prefill
    configuration["rust_gate_kv"] = args.rust_gate_kv
    configuration["rust_delta"] = args.rust_delta
    configuration["rust_int8"] = args.rust_int8
    if args.rust_dual_attn:
        configuration["rust_dual_attn"] = True
    configuration["rust_byte_attn"] = args.rust_byte_attn
    configuration["rust_short_mixer"] = args.rust_short_mixer
    configuration["rust_ple"] = args.rust_ple
    if args.window_limit:
        configuration["window_limit"] = args.window_limit
    configuration["rust_striped_k"] = args.rust_striped_k
    draft = configuration["draft"]
    with (
        torch.inference_mode(),
        api.signed_tables.lane_tables.single_route_tables()
        if signed_profile == "walsh84"
        else nullcontext(),
        api.signed_tables.lane_tables.verifier_panels(tuple(args.signed_panel))
        if args.signed_panel
        else nullcontext(),
        _linked_options(api, args),
        api.front.w3_single_down() if args.w3_single_down else nullcontext(),
        attn.long_first() if args.qsa_long_first else nullcontext(),
        api.mixed_decode() if args.rust_mixed_decode else nullcontext(),
        api.prefetch_grams() if args.prefetch_grams else nullcontext() as grams,
        api.fused_residual() if args.fused_residual else nullcontext() as residuals,
        attn.compact_suffix() if args.compact_qsa else nullcontext() as compact_calls,
        attn.rust_window() if args.rust_window else nullcontext() as windows,
        (
            attn.rust_scan(head_first=True)
            if args.delta_head_order
            else attn.rust_scan()
            if args.rust_scan
            else nullcontext()
        ) as scans,
        (
            attn.fused_delta_prepare(
                inline_decay=args.inline_decay, panels=args.delta_panels
            )
            if args.fused_delta_prepare
            else nullcontext()
        ) as fusions,
        (
            attn.pipelined_qsa(
                skip_empty=args.sparse_values,
                tail=args.sparse_tail,
                **({"grouped": True} if args.grouped_query_prefill else {}),
                **({"channel_blocks": True} if args.qsa_channel_blocks else {}),
                **(
                    {"prompt_tiles": args.qsa_prompt_tiles}
                    if args.qsa_prompt_tiles
                    else {}
                ),
            )
            if args.pipelined_qsa
            else nullcontext()
        ) as sparse,
        api.decoder(model, attn, rms=rms, router=True, **configuration) as runner,
        ExitStack() as sessions,
    ):
        if args.prompt_mixer:
            hooks_mixer = sessions.enter_context(
                runner.prompt_mixer(heads=True, head_tiles=args.prompt_head_tiles)
                if args.prompt_head_tiles
                else runner.prompt_mixer(heads=True)
                if args.prompt_heads
                else runner.prompt_mixer()
            )
        if args.bf16_prefill == "staged":
            sessions.enter_context(runner.staged_bf16_prefill())
            if args.jsonl:
                gate_hits = sessions.enter_context(api.front.observe())
        if args.staged_prefill:
            plan = (
                runner._linked_columns if args.w3_narrow else runner.w3_prefill_plan()
            )
            gate = runner.tables[0] if args.fused_gate_prefill else None
            sessions.enter_context(api.front._staged_prefill(plan, gate=gate))
            if args.fused_gate_prefill and args.jsonl:
                gate_hits = sessions.enter_context(api.front.observe())
        if args.prompt_routes:
            sessions.enter_context(api.front.prompt_routes())
        for size in dict.fromkeys(args.prefill_graph):
            runner.prepare_prefill(size)
        if args.reuse_suffix:
            runner.enable_suffix(
                wide=args.wide_suffix,
                series=args.series_suffix,
                double=args.double_suffix,
                quad=args.quad_suffix,
                octet=args.suffix_127,
                periodic=args.periodic_fields,
                count_hint=args.count_hint,
                prompt_lookup=args.prompt_lookup,
                code_lookup=args.code_lookup,
                prompt_lookup_127=args.prompt_lookup_127,
                repeat_edits=args.repeat_edits,
                guard_edits=args.guard_edits,
            )
        if args.rust_choice:
            runner.enable_rust_choice()
        if args.batch_size > 1:
            return concurrent(runner, tok, inputs, args, budget=budget)
        if args.reuse_prefix:
            prefix_report = sessions.enter_context(
                prefix_session.session(runner, attn, prefix_budget)
            )
        hooks = {"scan": scans, "fusion": fusions, "qsa": sparse, "join": residuals}
        if args.prompt_mixer:
            hooks["mixer"] = hooks_mixer
        if args.prefetch_grams:
            hooks["grams"] = grams
        enabled = {key: ctr for key, ctr in hooks.items() if ctr is not None}
        for ids in inputs:
            if (
                args.fused_gate_prefill or args.bf16_prefill == "staged"
            ) and args.jsonl:
                gate_hits.clear()
            if args.jsonl and enabled:
                before = {key: dict(ctr) for key, ctr in enabled.items()}
            timer = Timer() if args.jsonl else None
            if args.rust_choice and args.jsonl:
                choice_start = runner._rust_choice.hits
            with _prompt_projections(api, ids.size(1), args.prompt_rows):
                torch.cuda.synchronize()
                start = perf_counter()
                output, _ = runner.generate(ids, args.max_new_tokens, streamer=timer)
                torch.cuda.synchronize()
                elapsed = perf_counter() - start
            text = tok.decode(output, skip_special_tokens=True)
            if args.jsonl:
                if len(timer.times) != len(output) + 1:
                    raise RuntimeError("Incomplete streamer output")
                rate = None
                if len(output) > 1:
                    rate = (len(output) - 1) / (timer.times[-1] - timer.times[1])
                accepted = getattr(runner, "accepted", [])
                row = {
                    "engine": "stream" if configuration["accelerated"] else "classic",
                    "thinking": args.thinking,
                    "screen_head": args.screen_head,
                    **(
                        {
                            "rust_choice": True,
                            "choice_calls": runner._rust_choice.hits - choice_start,
                            "choice_bytes": runner._rust_choice.nbytes,
                        }
                        if args.rust_choice
                        else {}
                    ),
                    "screen_bits": args.screen_bits,
                    "rust_draft": args.rust_draft,
                    "rust_experts": args.rust_experts,
                    "rust_qkv": args.rust_qkv,
                    "rust_gate_kv": args.rust_gate_kv,
                    "gate_kv_bytes": getattr(runner, "gate_kv_bytes", 0),
                    "dflash_bits": None if args.dflux is not None else args.dflash_bits,
                    **(
                        {"dflux_bits": args.dflux_bits}
                        if args.dflux is not None
                        else {}
                    ),
                    "mtp_bits": args.mtp_bits,
                    "prefill_bytes": getattr(runner, "prefill_bytes", 0),
                    "draft": draft.kind if draft else None,
                    "proposal_depth": draft.depth if draft else 0,
                    "proposals": sum(runner.drafted)
                    if getattr(runner, "drafted", None) is not None
                    else (draft.depth * len(accepted) if draft else 0),
                    "matches": sum(accepted),
                    "verified_proposals": sum(getattr(runner, "checked", ())),
                    "adaptive": bool(draft and draft.adaptive),
                    "verification_blocks": len(accepted),
                    "ttft_seconds": timer.times[1] - start,
                    "decode_tok_s": rate,
                    "profile": args.profile or signed_profile or "user-cache",
                    "prompt_tokens": ids.size(1),
                    "generated_ids": output,
                    "eos": output[-1] in (248044, 248046),
                    "total_seconds": elapsed,
                    "text": text,
                }
                if args.signed_panel:
                    row["signed_panels"] = sorted(args.signed_panel)
                if args.reuse_prefix:
                    row["prefix_reuse"] = prefix_report()
                if budget is not None:
                    row["cuda_budget"] = gb10_memory.report(torch.cuda, budget)
                if args.prompt_ids:
                    row["prompt_ids"] = True
                if args.rust_pack:
                    row["rust_pack"] = True
                if args.direct_read is not None:
                    row["direct_read"] = args.direct_read
                if args.mapped_grams:
                    row["mapped_grams"] = True
                    if args.graph_grams:
                        row["graph_grams"] = args.graph_grams
                    if args.ahead_grams:
                        row["ahead_grams"] = True
                if args.compact_draft_graphs:
                    row["draft_graphs"] = len(runner.predictor.graphs)
                    row["direct_draft_lengths"] = list(runner.predictor.direct)
                if args.linked_commit:
                    row["linked_commit_plans"] = len(runner._commit_plans)
                if args.ranked_jobs:
                    row["ranked_jobs"] = True
                if args.bf16_tile_vectors:
                    row["bf16_tile_vectors"] = True
                if args.expert_major:
                    row["expert_major"] = True
                if args.expert_64:
                    row["expert_64"] = True
                if args.linked_ple:
                    row["linked_ple"] = runner.ple_panel is not None
                if args.mapped_pack:
                    row["mapped_pack"] = True
                if args.pinned_experts:
                    row["pinned_experts"] = True
                if args.expert_pages:
                    row["expert_pages"] = args.expert_pages
                if enabled:
                    row["prefill_dispatch"] = _prefill_dispatch(enabled, before)
                    row["capacity"] = runner.capacity
                if args.rust_embeddings:
                    row["rust_embeddings"] = True
                if args.mtp_thresholds is not None:
                    row["mtp_thresholds"] = args.mtp_thresholds
                if args.rust_trellis_fit:
                    row["rust_trellis_fit"] = args.trellis_fit_calls
                if args.rust_expert_fit:
                    row["rust_expert_fit"] = args.expert_fit_calls
                if args.rust_mixed_decode:
                    row["rust_mixed_decode"] = True
                if args.rust_shortlist:
                    row["rust_shortlist"] = True
                if args.dflux_compact_kv:
                    row["dflux_compact_kv"] = True
                if args.dflux_shared_graph or args.dflux_compact_kv:
                    row["dflux_shared_graph"] = True
                if args.dflux_cost is not None:
                    row["dflux_cost"] = args.dflux_cost
                if args.draft_ko_prefix is not None:
                    row["draft_ko_prefix"] = args.draft_ko_prefix
                if args.draft_tiers:
                    row["draft_tiers"] = True
                if args.rust_cyclic:
                    row["rust_cyclic"] = True
                if args.rust_w3:
                    row["rust_w3"] = True
                    if args.w3_gate:
                        row["w3_gate"] = args.w3_gate
                    if args.w3_narrow:
                        row["w3_narrow"] = sorted(
                            n
                            for n, b in runner.blocks.items()
                            if b.linked_experts == "narrow"
                        )
                if args.bf16_prefill:
                    row["bf16_prefill"] = args.bf16_prefill
                    if args.bf16_prefill == "staged":
                        row["bf16_expert_layers"] = gate_hits.count("exp_staged")
                if args.staged_prefill:
                    row["staged_prefill_requested"] = True
                    row["staged_column_bytes"] = plan.nbytes
                    if args.fused_gate_prefill:
                        row["fused_gate_prefill_requested"] = True
                        row["fused_gate_layers"] = gate_hits.count(
                            "w3_inverse"
                        ) + gate_hits.count("w3_prompt_inverse")
                if args.prompt_rows is not None:
                    row.update(_prompt_projection_record(gate_hits, ids.size(1), args))
                if args.prompt_routes:
                    route_replay = "prefill_replay" in gate_hits
                    row["prompt_route_layers"] = (
                        runner._prefill_graphs[ids.size(1)].route_layers
                        if route_replay
                        else sum(k.startswith("prompt_routes_") for k in gate_hits)
                    )
                    if route_replay:
                        row["prompt_route_replay"] = True
                        if args.bf16_prefill == "staged":
                            row["bf16_expert_layers"] = row["prompt_route_layers"]
                        else:
                            row["fused_gate_layers"] = row["prompt_route_layers"]
                if args.rust_h16:
                    row["rust_h16"] = True
                    if getattr(args, "h16_shared", False):
                        row["h16_shared"] = True
                    if getattr(args, "h16_table", False):
                        row["h16_table"] = True
                if args.reuse_suffix:
                    if args.wide_suffix:
                        row["wide_suffix"] = True
                        if args.rust_screen:
                            row["rust_screen"] = True
                        row["wide_blocks"] = runner.checked.count(15)
                        if args.series_suffix:
                            row["series_blocks"] = runner.series_blocks
                        if args.double_suffix:
                            row["double_blocks"] = runner.checked.count(31)
                            row["expert_tile"] = runner.blocks[32].expert_tile
                            if args.linked_bf16:
                                row["linked_bf16"] = runner.blocks[128].linked_bf16
                                if args.bf16_panel != "standard":
                                    block = runner.blocks[128]
                                    row["bf16_panel"] = block.bf16_panel
                                    row["bf16_panel_bytes"] = (
                                        0
                                        if block._bf16_panels is None
                                        else block._bf16_panels.nbytes
                                    )
                            if args.linked_layout:
                                row["linked_layout"] = runner.blocks[128].linked_layout
                                if args.prepare_int8:
                                    row["prepared_int8_bytes"] = runner.blocks[
                                        128
                                    ]._bf16_panels.nbytes
                            if args.linked_mixed:
                                row["linked_mixed"] = True
                            if args.linked_qsa:
                                row["linked_qsa"] = bool(runner.blocks[32].paired)
                                row["paired_steps"] = list(runner.paired_steps)
                                if args.qsa_fixed is not None:
                                    row["qsa_fixed"] = runner.blocks[128].fixed
                                if args.qsa_bands or args.qsa_fixed is not None:
                                    row["qsa_groups"] = list(runner.qsa_groups)
                                if args.reuse_preflight:
                                    row["reuse_preflight"] = True
                                    if args.share_preflight:
                                        row["share_preflight"] = True
                                    if args.device_preflight:
                                        row["device_preflight"] = True
                                    if args.fast_preflight:
                                        row["fast_preflight"] = True
                            if args.linked_shared:
                                row["linked_shared"] = runner.blocks[32].linked_shared
                            if args.linked_experts:
                                row["linked_experts"] = runner.blocks[32].linked_experts
                            if args.linked_rows:
                                row["linked_rows"] = runner.blocks[32].linked_rows
                            if args.linked_state:
                                row["linked_state"] = runner.blocks[32].linked_state
                            if args.linked_vocab128:
                                if args.prepare_vocab:
                                    row["prepared_vocab_bytes"] = runner.blocks[
                                        128
                                    ]._vocab_panel.nbytes
                                row["linked_vocab128"] = runner.blocks[
                                    128
                                ].rust_vocab128
                            if args.linked_vocab32:
                                row["linked_vocab32"] = runner.blocks[32].rust_vocab32
                            if args.attn_tile == 32:
                                row["attn_tile"] = runner.blocks[32].attn_tile
                            if args.rust_mixer:
                                row["rust_mixer"] = runner.blocks[32].rust_mixer
                        if args.quad_suffix:
                            row["quad_blocks"] = runner.checked.count(63)
                        if args.suffix_127:
                            row["octet_blocks"] = runner.checked.count(127)
                            if args.periodic_fields:
                                row["periodic_blocks"] = len(runner.periodic_steps)
                                if args.count_hint:
                                    row["cycle_cuts"] = runner.cycle_cuts
                                if args.cycle_width == 1024:
                                    row["cycles1024"] = runner.checked.count(1023)
                                if args.cycle_width >= 512:
                                    row["cycles512"] = runner.checked.count(511)
                                if args.cycle_width >= 256:
                                    row["cycle_width"] = runner.blocks[
                                        args.cycle_width
                                    ].width
                                    row["cycles256"] = runner.checked.count(255)
                    if args.prompt_lookup:
                        if args.code_lookup:
                            row["code_lookup"] = True
                        if args.prompt_lookup_127:
                            row["prompt_lookup_127"] = True
                        if args.repeat_edits:
                            row["repeat_edits"] = True
                        if args.guard_edits:
                            row["guard_edits"] = True
                        row["prompt_blocks"] = len(runner.prompt_spans)
                        row["prompt_proposals"] = sum(
                            runner.checked[i] for i, _ in runner.prompt_spans
                        )
                        row["prompt_matches"] = sum(
                            accepted[i] for i, _ in runner.prompt_spans
                        )
                    row["copied_proposals"] = sum(runner.copied)
                    row["mtp_steps"] = row["proposals"] - row["copied_proposals"]
                    row["copied_matches"] = sum(
                        max(0, n - 1)
                        for n, c in zip(accepted, runner.copied, strict=True)
                        if c
                    )
                if args.compact_qsa:
                    row["compact_qsa_launches_during_setup"] = len(compact_calls)
                if args.rust_striped_k:
                    row["rust_striped_k"] = runner.rust_striped_k
                if args.prefill_graph:
                    row["prefill_graph"] = ids.size(1) in args.prefill_graph
                if args.short_residual:
                    row["short_residual"] = runner.short_residual
                if args.rust_short_mixer:
                    row["rust_short_mixer"] = runner.rust_short_mixer
                if args.rust_byte_attn:
                    row["rust_byte_attn"] = runner.rust_byte_attn
                    row["rust_int8_bytes"] = runner.signed_bytes
                if args.native_head:
                    row["native_head"] = True
                if args.rust_dual_attn:
                    row["rust_dual_attn"] = runner.rust_dual_attn
                if args.rust_int8:
                    row["rust_int8"] = runner.rust_int8
                    if args.narrow_int8:
                        row["narrow_int8"] = runner.narrow_int8
                    row["rust_int8_bytes"] = runner.signed_bytes
                if args.fused_delta_prepare:
                    row["fused_delta_prepare_requested"] = True
                if args.inline_decay:
                    row["inline_decay_requested"] = True
                if args.delta_panels:
                    row["delta_panels_requested"] = True
                if args.pipelined_qsa:
                    row["pipelined_qsa_requested"] = True
                if args.sparse_values:
                    row["sparse_values_requested"] = True
                if args.sparse_tail:
                    row["sparse_tail_requested"] = True
                if args.grouped_query_prefill:
                    row["grouped_query_prefill_requested"] = True
                if args.qsa_channel_blocks:
                    row["qsa_channel_blocks_requested"] = True
                if args.prompt_head_tiles:
                    row["prompt_head_tiles_requested"] = args.prompt_head_tiles
                if args.qsa_prompt_tiles:
                    row["qsa_prompt_tiles_requested"] = args.qsa_prompt_tiles
                if args.fused_residual:
                    row["fused_residual_requested"] = True
                if args.rust_window:
                    row["rust_window_launches_during_setup"] = dict(windows)
                    if args.window_limit:
                        row["window_limit"] = runner.window_limit
                        row["window_factor_bytes"] = sum(
                            v.nbytes for _, v in runner._flex.buffers.values()
                        )
                if args.rust_scan:
                    row["rust_scan_requested"] = True
                if args.delta_head_order:
                    row["delta_head_order_requested"] = True
                if args.rust_delta:
                    row["rust_delta"] = True
                    row["delta_bytes"] = runner.delta_bytes
                if args.rust_ple:
                    row["rust_ple"] = runner.rust_ple
                if args.rust_attn_proj:
                    row["rust_attn_proj"] = True
                if getattr(args, "rust_paired_experts", False):
                    row["rust_paired_experts"] = True
                for flag in ("rust_vector_experts", "rust_vector_attn"):
                    if getattr(args, flag, False):
                        row[flag] = True
                print(json.dumps(row, ensure_ascii=False), flush=True)
            else:
                print(text, flush=True)
        if after_requests is not None:
            after_requests(runner, tok, inputs)


if __name__ == "__main__":
    main()
