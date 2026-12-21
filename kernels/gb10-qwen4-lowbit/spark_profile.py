"""Reproduce the two single-stream GB10 recipes with a full target vocabulary.

Use the standard generate.py parser, validation and model loader for both.
No generated answers, benchmark prompts or reference logits are used here.
"""

# Keep the two public command lines reviewable and test their expansion
# against explicit arguments before any model loading.
_COMMON = (
    "--engine",
    "stream",
    "--reserve-gib",
    "20",
    "--capacity",
    "32768",
    "--window-limit",
    "16",
    "--rust-shortlist",
    "--periodic-fields",
    "--linked-state",
    "--linked-vocab128",
    "--linked-qsa",
    "--expert-tile",
    "32",
    "--attn-tile",
    "32",
    "--rust-mixer",
)
_BF16 = (
    "--profile",
    "lossless-plus",
    "--rust-pack",
    "--mapped-grams",
    "--rust-attn-proj",
    "--rust-ple",
    "--rust-delta",
    "--rust-mtp7",
    "--linked-bf16",
)
_W3 = (
    "--prompt-mixer",
    "--retain-prefill",
    "--fused-gate-prefill",
    "--rust-int8-mtp7",
    "--linked-layout",
    "quad",
    "--linked-experts",
    "column",
    "--rust-gate-kv",
    "--rust-scan",
    "--fused-delta-prepare",
    "--fused-residual",
    "--pipelined-qsa",
    "--sparse-values",
)


_PREFILL = (
    "--prompt-mixer",
    "--rust-scan",
    "--fused-delta-prepare",
    "--fused-residual",
    "--pipelined-qsa",
    "--sparse-values",
)


def options(profile, cached=False):
    if profile == "bf16" and not cached:
        return _COMMON + _BF16
    if profile == "w3":
        return _COMMON + _W3 + (() if cached else ("--profile", "ring-mid"))
    raise ValueError(
        "Use bf16 with the original snapshot or w3 with an optional ring-mid cache"
    )


def expand(parser, args):
    if args.spark is None:
        return args
    if args.spark == "bf16" and (args.cached or args.save_cache):
        parser.error(
            "--spark bf16 uses the original checkpoint and does not load or save a quantized cache"
        )
    if args.cached is not None and args.save_cache is not None:
        parser.error(
            "Choose a prebuilt --cached file or a fresh --save-cache destination"
        )
    # Derive defaults using the very same parser. Do not overwrite an
    # explicitly requested conflicting policy such as target screening.
    defaults = parser.parse_intermixed_args(["snapshot"])
    flags = options(args.spark, args.cached is not None)
    if args.bf16_prefill:
        flags += _PREFILL
    chosen = parser.parse_intermixed_args(["snapshot", *flags])
    keep = {
        "root",
        "prompts",
        "jsonl",
        "max_new_tokens",
        "prompt_ids",
        "reuse_preflight",
        "share_preflight",
        "device_preflight",
        "fast_preflight",
        "ranked_jobs",
        "bf16_tile_vectors",
        "bf16_panel",
        "prepare_vocab",
        "prompt_routes",
        "prompt_rows",
        "expert_major",
        "expert_64",
        "prompt_heads",
        "prompt_head_tiles",
        "grouped_query_prefill",
        "qsa_channel_blocks",
        "qsa_prompt_tiles",
        "linked_rows",
        "qsa_bands",
        "qsa_fixed",
        "cycle_width",
        "count_hint",
        "prompt_lookup",
        "code_lookup",
        "rust_choice",
        "compact_draft_graphs",
        "linked_ple",
        "linked_commit",
        "short_residual",
        "bf16_prefill",
        "inline_decay",
        "delta_panels",
        "delta_head_order",
        "thinking",
        "cached",
        "save_cache",
        "records",
    }
    keep.add("linked_shared")
    if args.prompt_routes:
        keep.add("prefill_graph")
    if args.spark == "bf16":
        keep.update(("graph_grams", "ahead_grams"))
    elif args.spark == "w3":
        keep.update(("narrow_int8", "w3_narrow", "prepare_int8"))
    if args.reserve_gib is not None:
        keep.add("reserve_gib")
    for key, value in vars(args).items():
        if key in keep:
            setattr(chosen, key, value)
        elif (
            key != "spark"
            and value != getattr(defaults, key)
            and value != getattr(chosen, key)
        ):
            parser.error(
                f"--spark {args.spark} conflicts with {key}. Use explicit options to change the measured execution policy."
            )
    return chosen


def wide(parser, args):
    """Set a single, fully specified 1024-row policy before normal validation."""
    if args.spark is not None:
        parser.error("Choose one of --spark and --spark-1024")
    if args.cycle_width is not None or args.qsa_bands:
        parser.error("Use --spark to choose a different cycle width or QSA policy")
    mode = args.spark_1024
    args.spark_1024 = None
    args.spark = mode
    flags = {
        "cycle_width": 1024,
        "qsa_fixed": 8,
        "linked_rows": "fused",
        "linked_shared": True,
        "linked_ple": True,
        "device_preflight": True,
        "linked_commit": True,
        "compact_draft_graphs": True,
        "count_hint": True,
    }
    if mode == "bf16":
        flags.update(graph_grams="recent", ahead_grams=True)
    else:
        flags.update(narrow_int8=True, w3_narrow=True)
    for key, value in flags.items():
        given = getattr(args, key)
        if given is not None and given is not False and given != value:
            parser.error(
                f"--spark-1024 {mode} conflicts with --{key.replace('_', '-')}"
            )
        setattr(args, key, value)


def long_prompt(parser, args):
    """Long single prompts only. Keep all earlier presets unchanged."""
    mode = args.spark_long
    if args.spark is not None or args.spark_1024 is not None:
        parser.error("Choose only one of --spark-long, --spark-1024 and --spark")
    args.spark_long = None
    args.spark_1024 = mode
    flags = {
        "grouped_query_prefill": True,
        "qsa_prompt_tiles": "values8",
        "prompt_heads": True,
        "prompt_rows": 128,
        "delta_panels": True,
        "delta_head_order": True,
    }
    if mode == "bf16":
        flags["bf16_prefill"] = "staged"
    for key, value in flags.items():
        given = getattr(args, key)
        if given is not None and given is not False and given != value:
            parser.error(
                f"--spark-long {mode} conflicts with --{key.replace('_', '-')}"
            )
        setattr(args, key, value)
