"""Inspect all GB10 PTX signatures without loading a driver or importing Torch.

--recompile builds a fresh copy from Rust with the pinned local toolchain.
--build also compares every packaged Python and PTX file to the source tree
and the HF build's SHA-256 inventory. Include the RMSNorm package when
checking all builds. Benchmarks and rendered cards are checked directly
against their sources. The inventory is not a signature.
"""

import argparse
import base64
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import tomllib
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
RMS = "gb10-rmsnorm-gated"
BINARY = "gb10-binary-draft"
ATTENTION = "gb10-qwen4-attention"
LOWBIT = "gb10-qwen4-lowbit"
EXPECTED = {
    BINARY: {
        "act128": 3,
        "cut_high": 4,
        "cut_low": 4,
        "pick_high": 2,
        "pick_low": 2,
        "cut_masks": 4,
        "cut_emit": 4,
        "input_tile": 4,
        "rank_tile": 6,
        **{
            f"vec_{op}_{b}_{nw}": 6
            for op, nw in (("q", 4), ("o", 8), ("up", 4), ("down", 2))
            for b in (4, 8)
        },
        **{
            f"block{k}_{b}_{warps}": 5
            for k, warps in ((2048, 4), (2048, 8), (4096, 8), (6144, 8))
            for b in (4, 8)
        },
        **{f"input{g}": 4 for g in (128, 256)},
        **{f"rank{g}_{d}": 6 for g in (128, 256) for d in range(1, 9)},
    },
    ATTENTION: {
        "score": 3,
        "index4": 3,
        "index8": 3,
        "attend": 5,
        "attend_prefetch": 5,
        "attend_sparse": 5,
        "attend_grouped": 5,
        "attend_channels": 5,
        "attend_bands": 5,
        "attend_pairs": 5,
        "attend_bands8": 5,
        "attend_pairs8": 5,
        "batch_delta4": 9,
        "batch_delta8": 9,
        "batch_delta16": 9,
        "batch_delta16_l8": 9,
        "batch_delta16_v8": 9,
        "batch_delta_restore": 1,
        "batch_delta16_e8": 9,
        "batch_delta_restore_e8": 2,
        "batch_delta_pack_e8": 2,
        "batch_delta4_e8": 9,
        "batch_delta_restore_e8_w4": 2,
        "batch_delta_pack_e8_w4": 2,
        "batch_delta16_l16": 9,
        "defer4": 10,
        "defer8": 10,
        "defer_flex": 10,
        "defer_leaves": 10,
        "verify8": 9,
        "verify_leaves": 9,
        "verify16": 9,
        "carry16": 9,
        "fused_delta_prepare": 13,
        "fused_delta_inline": 11,
        "fused_delta_panels": 11,
        "delta_exp_bits": 2,
        "prefill_rates": 6,
        "prefill_rates_rows": 6,
        "attend_tail": 6,
        "attend_short_tail": 6,
        "attend_sparse_tail": 6,
        "common_qsa": 9,
        "delta_equal": 9,
        "save_bf12": 5,
        "match_bf12": 4,
        "read_bf12": 3,
        "fix_bf12": 3,
        "test_bf12": 4,
        "solve": 3,
        "delta_scan": 10,
        "delta_scan_heads": 10,
        "delta_scan_rows": 10,
        "delta_scan_start": 10,
        "delta_scan_flat": 10,
        "equations": 8,
        "query_tiles": 7,
        "query_pairs": 8,
        "value_pairs": 9,
        "query_striped": 7,
        "query_gather2": 7,
        "query_gather4": 7,
        "query_transpose4": 7,
        "value_tiles": 8,
        "group_value": 6,
        "group_long_first": 7,
        **{
            f"{mode}{cap}": nargs
            for mode, nargs in (("prefill", 2), ("merged", 2), ("decode", 3))
            for cap in (1024, 2048, 4096, 8192)
        },
    },
    LOWBIT: {
        "mix": 4,
        "fanout": 4,
        "mid_up": 8,
        "mid_down": 8,
        "wide_up": 8,
        "gather_jobs": 2,
        "gather_vectors": 4,
        "gather_many": 2,
        "gather_live": 3,
        "ring2": 6,
        "ring3": 6,
        "gather_tiles": 2,
        "gather_tiles_live": 3,
        "gather_tile_vectors": 4,
        "gather_tile_vectors_live": 5,
        "compact_tiles": 3,
        "compact_wide": 3,
        **{
            f"{order}_jobs_{n}": 4
            for order in ("rank", "expert", "broad")
            for n in (256, 512, 1024)
        },
        **{f"prompt_routes_{n}": 7 for n in (128, 512, 1024, 2048)},
        "preflight_bits": 6,
        "linked_commit": 3,
        "ple_project32": 3,
        "tiled_up": 6,
        "broad_up": 6,
        "broad_down": 6,
        **{
            f"mixed_{mode}{side}": 13
            for mode in ("", "unrolled_", "tiles_", "one_", "short_", "mid_", "long_")
            for side in ("up", "down")
        },
        "tiled_down": 6,
        "vector_tiled_up": 6,
        "vector_tiled_down": 6,
        "ring_pair2": 6,
        "ring_pair3": 6,
        "ring_h16": 7,
        "match_h16": 2,
        "ps_up": 11,
        "ps_down": 11,
        "ps_restore": 8,
        "ph_up": 11,
        "ph_down": 11,
        "pw_up": 11,
        "pw_down": 11,
        **{f"byte_{k}_{n}": 6 for k in (2048, 4096) for n in range(1, 9)},
        **{f"dual_2048_{d}": 6 for d in range(2, 9)},
        **{f"dual_4096_{d}": 6 for d in (3, 5, 6)},
        **{f"nq_{k}_{d}": 6 for k in (2048, 4096) for d in range(1, 9)},
        **{f"sq_2048_{d}": 6 for d in (1, 2, 4, 6, 8, 14, 16)},
        **{f"sq_4096_{d}": 6 for d in (4, 6, 8, 10, 12, 14, 16)},
        **{
            f"panel_i8_{kind}_{k}_32": 6
            for kind in ("paired", "mixed")
            for k in (2048, 4096)
        },
        **{f"panel_i8_mixed_{k}_128": 6 for k in (2048, 4096)},
        **{f"panel_i8_quad_{k}_128": 6 for k in (2048, 4096)},
        "panel_i8_query_2048_128": 6,
        **{f"panel_i8_{k}_{d}": 6 for k in (2048, 4096) for d in (20, 24, 26, 28, 32)},
        "delta_ab": 4,
        "linked_down": 3,
        "linked_gate": 7,
        **{f"shared_down_d{d}": 3 for d in (1, 2, 4, 8, 16)},
        "ple_grams": 5,
        "ple_residual": 6,
        "ple_independent_ids": 6,
        "ple_independent_filter": 7,
        "residual_norm": 6,
        "residual_decode": 6,
        "hc_tail_prepare": 6,
        "hc_tail_exact": 12,
        "hc_tail_i8": 10,
        "ph_restore": 8,
        "pw_restore": 8,
        "w2_up": 9,
        "w2_down": 9,
        "w2_restore": 6,
        "w3_up": 9,
        "w3_vectors_up": 9,
        "w3_vectors_down": 9,
        "w3_narrow_up": 9,
        "w3_narrow_down": 9,
        "prompt_gate": 7,
        "prompt_rates": 9,
        "prompt_decay": 9,
        "prompt_decay_all": 2,
        **{
            f"w3_{layout}_gate_{mode}": 10
            for layout in ("vectors", "narrow")
            for mode in ("serial", "shared", "twin")
        },
        "w3_vector_tiles_up": 8,
        "w3_vector_tiles_down": 8,
        "w3_column_tiles_up": 8,
        "w3_broad_tiles_up": 8,
        "w3_broad_tiles_down": 8,
        "w3_reuse_tiles_up": 8,
        "w3_column_tiles_down": 8,
        "w3_down": 9,
        "w3_restore": 6,
        "lane_dictionary": 2,
        "lane_assign": 3,
        "walsh_assign": 3,
        "sign_dictionary": 2,
        "sign_assign": 3,
        "sign_walsh_assign": 3,
        "sign_pack": 3,
        "radix84_pack": 3,
        "quint84_pack": 3,
        **{
            f"quint84_{f}_{s}": 6
            for f in ("digits", "mul", "pair16", "pair8", "pair16d", "pair8d")
            for s in ("up", "down")
        },
        **{f"{f}_warp_{s}": 6 for f in ("dual84", "quint84") for s in ("up", "down")},
        **{
            f"{family}{tail}_{side}": 6
            for family in ("radix84", "stripe84", "dual84", "quint84")
            for tail in ("", "_batch", "_token", "_vector")
            for side in ("up", "down")
        },
        **{
            f"sign128_31_fix{cap}{tail}_{side}": 6
            for cap in (320, 2048)
            for tail in ("", "_batch", "_token")
            for side in ("up", "down")
        },
        **{
            f"sign128_{bits}{kind}_{side}": 6
            for bits in (23, 31, 32)
            for kind in ("", "_batch", "_stream", "_vector", "_token")
            if bits != 32 or kind in ("", "_batch")
            for side in ("up", "down")
        },
        **{
            f"walsh{bits}{kind}_{side}": 6
            for bits in (25, 35, 40)
            for kind in ("", "_batch", "_stream", "_vector")
            if bits != 40 or kind in ("", "_batch")
            for side in ("up", "down")
        },
        "lane_pack": 3,
        "pair25_assign": 3,
        "pair35_assign": 3,
        "pair_pack": 3,
        "pair25_up": 6,
        "pair25_down": 6,
        "pair25_batch_up": 6,
        "pair25_batch_down": 6,
        "pair35_up": 6,
        "pair35_down": 6,
        "pair35_batch_up": 6,
        "pair35_batch_down": 6,
        "pair40_up": 6,
        "pair40_down": 6,
        "pair40_batch_up": 6,
        "pair40_batch_down": 6,
        "lane25_up": 6,
        "lane25_down": 6,
        "lane35_up": 6,
        "lane35_down": 6,
        "lane40_up": 6,
        "lane40_down": 6,
        "lane_jobs": 4,
        **{
            f"lane{bits}_stream_{side}": 6
            for bits in (25, 35)
            for side in ("up", "down")
        },
        **{
            f"lane{bits}_vector_{side}": 6
            for bits in (25, 35)
            for side in ("up", "down")
        },
        "lane25_batch_up": 6,
        "lane25_batch_down": 6,
        "lane35_batch_up": 6,
        "lane35_batch_down": 6,
        "lane40_batch_up": 6,
        "lane40_batch_down": 6,
        "p4_up": 6,
        "prefix_dictionary": 2,
        "prefix_encode": 3,
        "prefix_tile2": 3,
        "prefix_tile3": 3,
        "prefix_tile4": 3,
        "prefix2_up": 6,
        "prefix2_down": 6,
        "prefix3_up": 6,
        "prefix3_down": 6,
        "p4_down": 6,
        "p4_encode": 4,
        "p4_lookup": 4,
        "p4_dictionary": 2,
        "trellis2_first": 7,
        "trellis2_pos": 10,
        "trellis2_neg": 10,
        "trellis_first": 8,
        "trellis_pos": 13,
        "trellis_neg": 13,
        "trellis_search": 5,
        "residual_path7": 5,
        "dflux_window8": 7,
        "zmax_tile256": 2,
        "zmax_row970": 2,
        "vocab4_d32": 6,
        "vocab4_d128": 6,
        "vocab12_d32": 6,
        "vocab12_d128": 6,
        "vocab_prepared_d128": 4,
        "vocab4_seed": 7,
        "vocab4_score": 9,
        "native_head2": 9,
        "native_head4": 9,
        "native_head8": 9,
        "panel_fit2": 11,
        "panel_fit3": 11,
        "panel_rank2": 9,
        "panel_rank3": 9,
        "survivor_cyc2": 7,
        "survivor_cyc3": 7,
        "survivor_exp2": 7,
        "survivor_exp3": 7,
        "survivor_ple2": 7,
        "survivor_ple3": 7,
        "expert_stamps": 5,
        "expert_equal": 7,
        "expert_filter": 7,
        "expert_rank_rows": 5,
        "expert_remap": 5,
        "token_sizes": 2,
        "token_pack": 5,
        "token_rows": 7,
        "ple_sizes": 2,
        "ple_pack": 4,
        "ple_scales": 4,
        "ple_rows": 9,
        "p4_restore": 3,
        **{
            f"{fmt}_tiles_{part}": 8
            for fmt in ("w2", "w3", "w3_planar", "w3_roll", "w3_roll_fp32", "p4")
            for part in ("up", "down")
        },
        **{
            f"recover{b}{flag}_{part}": 8
            for b in (2, 3)
            for flag in ("", "t", "e4", "h16")
            for part in ("up", "down")
        },
        "screen16": 8,
        "screen32": 8,
        **{
            f"mixer_{kind}{part}{width}": argc
            for kind, argc in (("", 7), ("i8_", 5))
            for part in ("down", "up")
            for width in (8, 16)
        },
        "mixer_down32": 6,
        "mixer_down64": 6,
        "mixer_down128": 6,
        "mixer_up32": 6,
        "mixer_up64": 6,
        **{
            f"mixer_i8_{name}": 4
            for name in ("down32", "down64", "down128", "up32", "up64")
        },
        "bf12_pack": 6,
        "bf12_literals": 5,
        "bf12_compare": 7,
        "zero_copy_grams": 4,
        "exp_pack": 4,
        "exp_side": 4,
        "exp_restore": 4,
        "vexp_restore": 4,
        "zip_plan": 3,
        "zip_side": 4,
        "zip_restore": 4,
        "zip_up": 6,
        "zip_down": 6,
        "vzip_restore": 4,
        "vzip_up": 6,
        "vzip_down": 6,
        "vzip_tiled_up": 6,
        "vzip_tiled_down": 6,
        "attn_in_d32": 8,
        "bf16_in128": 8,
        "bf16_out128": 8,
        "bf16_compact_in128": 9,
        "bf16_compact_out128": 9,
        "bf16_prepared_in128": 5,
        "bf16_prepared_out128": 5,
        "narrow_bf_24": 8,
        "narrow_bf_54": 8,
        "narrow_bf_68": 8,
        "narrow_bf_74": 8,
        "narrow_bf_84": 8,
        "narrow_bf_98": 8,
        "attn_out_shared": 5,
        "vattn_out_shared": 5,
        **{f"vattn_out_d{d}": 5 for d in (1, 2, 4, 6, 8, 10, 12, 14, 16)},
        **{f"vattn_in_d{d}": 8 for d in (1, 2, 4, 6, 8, 10, 12, 14, 16)},
        **{f"qkv_d{d}": 5 for d in (1, 2, 4, 6, 8, 10, 12, 14, 16)},
        **{f"attn_out_d{d}": 5 for d in (1, 2, 4, 6, 8, 10, 12, 14, 16)},
        **{f"attn_in_d{d}": 8 for d in (1, 2, 4, 6, 8, 10, 12, 14, 16)},
        **{f"gate_kv_d{d}": 7 for d in (1, 2, 4, 6, 8, 10, 12, 14, 16)},
        "w3_one_up": 9,
        "w3_one_down": 9,
        "w3_mid_up": 9,
        "w3_mid_down": 9,
        "w3_long_up": 9,
        "w3_long_down": 9,
        "w3_staged_short_up": 9,
        "w3_staged_short_down": 9,
        "w3_staged_mid_up": 9,
        "w3_staged_mid_down": 9,
        "w3_staged_long_up": 9,
        "w3_staged_long_down": 9,
        "prompt_heads": 7,
        "prompt_heads_rows64": 7,
        "prompt_heads_panels64": 7,
        "prompt_mix32": 9,
        "prompt_mix64": 9,
        "w3_inverse": 3,
        "w3_fused_one_up": 11,
        **{
            f"w3_fused_{size}_{side}": 11 if side == "up" else 9
            for size in ("short", "mid", "long")
            for side in ("up", "down")
        },
        "p4_one_up": 9,
        "p4_short_up": 9,
        "p4_short_down": 9,
        "p4_mid_up": 9,
        "p4_mid_down": 9,
        "exp_fused_one_up": 9,
        **{
            f"{family}_rows{width}_{side}": (
                11 if family == "w3" and side == "up" else 9
            )
            for family in ("w3", "exp")
            for width in (96, 128)
            for side in ("up", "down")
        },
        **{
            f"exp_fused_{size}_{side}": 9
            for size in ("short", "mid", "long")
            for side in ("up", "down")
        },
        "exp_up": 6,
        "exp_down": 6,
        **{
            f"{family}_{mode}_{which}": 7
            for family in ("exp", "zip", "vzip")
            for mode in ("one", "short", "mid", "long")
            for which in ("up", "down")
        },
        **{
            f"project4_k{k}_d{d}x{r}": 6
            for k, widths in (
                (2048, ((6, 4), (8, 2), (10, 2), (12, 4), (16, 4))),
                (4096, ((8, 2),)),
            )
            for d, r in widths
        },
        **{
            f"project{bits}_k{k}_d{d}": 6
            for bits in (4, 8, 12)
            for k in (2048, 4096)
            for d in (4, 6, 8, 10, 12, 16)
            if d != 4 or (bits != 4 and k == 4096)
        },
    },
}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def signatures(text):
    # Strict grammar for the checked-in output of our pinned LLVM.
    text = re.sub(r"//[^\n]*", "", text)
    for key, value in (
        ("version", "9.0"),
        ("target", "sm_121"),
        ("address_size", "64"),
    ):
        check(
            re.findall(rf"(?m)^\.{key}[ \t]+(\S+)[ \t]*$", text) == [value],
            f"Wrong PTX {key}",
        )
    entries = {}
    for name, args in re.findall(r"\.visible\s+\.entry\s+(\w+)\s*\(([^)]*)\)", text):
        check(name not in entries, f"Duplicate entry {name}")
        params = args.split(",")
        for i, param in enumerate(params):
            if (name in ("panel_fit2", "panel_fit3") and i == 10) or (
                name in ("panel_rank2", "panel_rank3") and i == 8
            ):
                check(
                    param.split() == [".param", ".u64", f"{name}_param_{i}"],
                    f"Expected a panel geometry word for {name}",
                )
                continue
            if name in ("prompt_mix32", "prompt_mix64") and i == 8:
                check(
                    param.split() == [".param", ".u64", f"{name}_param_{i}"],
                    "Expected the row count and injection flag",
                )
                continue
            if name.startswith("prompt_routes_") and i == 6:
                check(
                    param.split() == [".param", ".u64", f"{name}_param_{i}"],
                    "Expected prompt route count",
                )
                continue
            if name == "w3_inverse" and i == 2:
                check(
                    param.split() == [".param", ".u64", f"{name}_param_{i}"],
                    "Expected the route count for the inverse permutation",
                )
                continue
            if name == "vocab4_score" and i == 8:
                check(
                    param.split() == [".param", ".u64", f"{name}_param_{i}"],
                    "Expected W4 position count",
                )
                continue
            if name.startswith("survivor_") and i == 6:
                check(
                    param.split() == [".param", ".u64", f"{name}_param_{i}"],
                    f"Unexpected path count for {name}",
                )
                continue
            if (
                (
                    re.fullmatch(
                        r"(?:p4|prefix[23]|(?:lane|walsh)(?:25|35|40)(?:_batch|_stream|_vector)?|(?:radix84|stripe84|dual84|quint84)(?:_batch|_token|_vector)?|(?:dual84|quint84)_warp|quint84_(?:digits|mul|pair(?:8|16)d?)|sign128_31_fix(?:320|2048)(?:_batch|_token)?|sign128_(?:23|31|32)(?:_batch|_stream|_vector|_token)?|pair(?:25|35|40)(?:_batch)?)_(?:up|down)",
                        name,
                    )
                    and i == 5
                )
                or (name in ("p4_encode", "p4_lookup", "lane_jobs") and i == 3)
                or (
                    (
                        name
                        in (
                            "lane_pack",
                            "pair_pack",
                            "sign_pack",
                            "radix84_pack",
                            "quint84_pack",
                        )
                        or re.fullmatch("prefix_tile[234]", name)
                    )
                    and i == 2
                )
            ):
                check(
                    param.split() == [".param", ".u64", f"{name}_param_{i}"],
                    f"Expected a microscale control word for {name}",
                )
                continue
            if re.fullmatch(r"mixer_(?:i8_)?(?:down|up)(?:8|16)", name) and i == (
                4 if name.startswith("mixer_i8_") else 6
            ):
                check(
                    param.split() == [".param", ".u64", f"{name}_param_{i}"],
                    f"Expected the active row count at {name} parameter {i}",
                )
                continue
            if name in ("cut_high", "cut_low", "cut_masks", "cut_emit") and i == 3:
                check(
                    param.split() == [".param", ".u64", f"{name}_param_{i}"],
                    "Expected the row count in the single-position shortlist",
                )
                continue
            if (name, i) in (
                ("preflight_bits", 5),
                ("linked_commit", 2),
                ("hc_tail_exact", 11),
                ("hc_tail_i8", 9),
                ("prompt_heads", 6),
                ("prompt_heads_rows64", 6),
                ("prompt_heads_panels64", 6),
                ("bf12_pack", 5),
                ("bf12_literals", 4),
                ("bf12_compare", 6),
                ("zero_copy_grams", 3),
                ("token_rows", 6),
                ("ple_rows", 8),
                ("delta_scan", 9),
                ("delta_scan_heads", 9),
                ("delta_scan_rows", 9),
                ("delta_scan_start", 9),
                ("delta_scan_flat", 9),
                ("defer4", 9),
                ("defer8", 9),
                ("defer_flex", 9),
                ("defer_leaves", 9),
                ("verify8", 8),
                ("verify_leaves", 8),
                ("verify16", 8),
                ("save_bf12", 4),
                ("match_bf12", 3),
                ("read_bf12", 2),
                ("fix_bf12", 2),
                ("test_bf12", 3),
                ("fused_delta_prepare", 12),
                ("fused_delta_inline", 10),
                ("fused_delta_panels", 10),
                ("prefill_rates", 5),
                ("prefill_rates_rows", 5),
                ("bf16_compact_in128", 8),
                ("bf16_compact_out128", 8),
                ("vocab_prepared_d128", 3),
                ("bf16_prepared_in128", 4),
                ("bf16_prepared_out128", 4),
                ("query_pairs", 7),
                ("value_pairs", 8),
                ("group_long_first", 6),
                ("attend_tail", 5),
                ("attend_short_tail", 5),
                ("attend_sparse_tail", 5),
                ("expert_equal", 6),
                ("expert_filter", 6),
                ("prompt_gate", 6),
                ("prompt_rates", 8),
                ("prompt_decay", 8),
            ):
                check(
                    param.split() == [".param", ".u64", f"{name}_param_{i}"],
                    f"Expected an integer control for {name}",
                )
                continue
            if name.startswith("mixed_") and i == 12:
                check(
                    param.split() == [".param", ".u64", f"{name}_param_{i}"],
                    f"Expected the W3/P4 selection for {name}",
                )
                continue
            if (
                re.fullmatch("w3_(vectors|narrow)_gate_(serial|shared|twin)", name)
                and i == 9
            ):
                check(
                    param.split() == [".param", ".u64", f"{name}_param_{i}"],
                    f"Expected the gated W3 slot word at {name}",
                )
                continue
            if name in ("compact_tiles", "compact_wide") and i == 2:
                check(
                    param.split() == [".param", ".u64", f"{name}_param_{i}"],
                    f"Expected the input slot count for {name}",
                )
                continue
            if (
                name
                in (
                    "w2_up",
                    "w2_down",
                    "w3_up",
                    "w3_down",
                    "w3_vectors_up",
                    "w3_vectors_down",
                    "w3_narrow_up",
                    "w3_narrow_down",
                )
                and i == 8
            ):
                check(
                    param.split() == [".param", ".u64", f"{name}_param_{i}"],
                    f"Expected the W3 control word at {name} parameter {i}",
                )
                continue
            if (
                name in ("ph_up", "ph_down", "pw_up", "pw_down", "ps_up", "ps_down")
                and i == 10
            ):
                check(
                    param.split() == [".param", ".u64", f"{name}_param_{i}"],
                    f"Expected the H16 control word at {name} parameter {i}",
                )
                continue
            check(
                param.split()
                == [".param", ".u64", ".ptr", ".align", "1", f"{name}_param_{i}"],
                f"Expected a 64-bit device pointer at {name} parameter {i}",
            )
        entries[name] = len(params)
    check(len(entries) == len(re.findall(r"\.entry\b", text)), "Unrecognized entry")
    return entries


def config(root):
    spec = tomllib.loads((root / "build.toml").read_text())
    general = spec["general"]
    backend = spec["torch-noarch"]
    check(
        general["name"] == root.name
        and general["backends"] == ["cuda"]
        and general["edition"] == 6,
        f"Different builder target in {root.name}",
    )
    check(
        backend["cuda_capabilities"] == ["12.1"] and "ptx" in backend["pyext"],
        f"Check PTX packaging and GPU capabilities in {root.name}",
    )


def contents(folder):
    """Only the generated Python caches can be absent from a flat manifest."""
    names = set()
    for path in folder.iterdir():
        if path.name == "__pycache__" and path.is_dir() and not path.is_symlink():
            continue
        check(path.is_file() and not path.is_symlink(), f"Unexpected entry {path.name}")
        names.add(path.name)
    return names


def verify_extras(root):
    """Compare files shipped next to the variant, outside the digest."""
    config = tomllib.loads((root / "build.toml").read_text())["general"]
    repo = config["hub"]["repo-id"]
    check(
        repo == f"huggingface-KREW/{root.name}",
        f"Unexpected Hub destination for {root.name}",
    )
    card = (root / "CARD.md").read_text()
    card = card.replace("{{ repo_id }}", repo).replace(
        "{{ version }}", str(config["version"])
    )
    build = root / "build"
    check(
        card.rstrip("\n") == (build / "CARD.md").read_text().rstrip("\n"),
        f"Stale rendered card in {root.name}",
    )
    source, target = root / "benchmarks", build / "benchmarks"
    check(
        contents(source) == contents(target) == {"benchmark.py"}
        and (source / "benchmark.py").read_bytes()
        == (target / "benchmark.py").read_bytes(),
        f"Stale benchmark in {root.name}",
    )


def verify_build(root, source):
    target = root / "build/torch-cuda"
    metadata = json.loads((target / "metadata.json").read_text())
    backend = {"type": "cuda"}
    if root.name != RMS:
        backend["archs"] = ["12.1"]
    check(
        metadata["name"] == root.name and metadata["backend"] == backend,
        f"Wrong binary target in {root.name}",
    )
    check(metadata["digest"]["algorithm"] == "sha256", "Expected SHA-256")
    files = metadata["digest"]["files"]
    for path in source.iterdir():
        if path.suffix in (".py", ".ptx", ".pyi"):
            check(
                path.name in files
                and path.read_bytes() == (target / path.name).read_bytes(),
                f"Stale build of {root.name}/{path.name}",
            )
    # A copy over an earlier build can leave files outside the inventory.
    manifest = set(files)
    actual = contents(target) - {"metadata.json"}
    allowed = {p.name for p in source.iterdir() if p.suffix in (".py", ".ptx", ".pyi")}
    allowed.update(("_ops.py", "symbols.json"))
    check(
        actual == manifest and manifest <= allowed,
        f"Unexpected packaged files in {root.name}: {sorted((actual ^ manifest) | (manifest - allowed))}",
    )
    for name, declared in files.items():
        check(
            Path(name).name == name and name not in ("", ".", ".."),
            "Expected a flat package",
        )
        raw = (target / name).read_bytes()
        digest = base64.b64encode(hashlib.sha256(raw).digest()).decode("ascii")
        check(digest == declared, f"Invalid packaged digest for {root.name}/{name}")


def verify_api(name, metadata, index):
    """Check the entry points that people can find via kernels describe-api."""
    expected = {
        RMS: {"rms_norm_gated", "rms_norm_gated_exact", "rms_norm_gated_gb10"},
        BINARY: {
            "prepare_binary_draft",
            "prepare_block_linear",
            "prepare_mtp_projection",
        },
        ATTENTION: {"decode_attention", "optimize"},
        LOWBIT: {"decoder", "prepare_", "load_lossless", "load_mtp", "load_quantized"},
    }
    check(
        "symbols.json" in metadata["digest"]["files"]
        and index["schema_version"] == 1
        and index["module"] == metadata["id"],
        f"Wrong API manifest for {name}",
    )
    found = {
        item["name"]
        for item in index["functions"]
        if item["kind"] == "function" and item["signature"] is not None
    }
    check(
        expected[name] <= found,
        f"Missing HF exports in {name}: {sorted(expected[name] - found)}",
    )


def screen_sass(text, width):
    """Separate rounding must survive assembly. Source modifiers alone are insufficient."""

    def instructions(name):
        return len(re.findall(rf"\b{name}\b", text))

    check(
        re.search(rf"Function\s*:\s*screen{width}\b", text) is not None
        and instructions("FFMA") == 0
        and instructions("IMMA") >= width // 2
        and instructions("FMUL") >= 2 * width
        and instructions("FADD") >= 2 * width,
        f"Check separate W4 score and bound rounding in screen{width}",
    )


def rates_ptx(text, name="prefill_rates"):
    entry = re.search(r"(?ms)^\.visible \.entry " + name + r"\(.*?^}", text)
    check(entry is not None, "Missing " + name)
    body = re.sub(r"//[^\n]*", "", entry.group(0))
    check(
        body.count("shfl.sync.idx.b32") == 16
        and body.count("add.rn.f32") == 18
        and "%ctaid.y" in body
        and "%nctaid.x" in body
        and all(k not in body for k in (".local ", ".ftz", "bar.sync", "fma.")),
        "Unexpected decay scan or arithmetic",
    )


def fused_prepare_ptx(text):
    entry = re.search(r"(?ms)^\.visible \.entry fused_delta_prepare\(.*?^}", text)
    check(entry is not None, "Missing fused_delta_prepare")
    body = re.sub(r"//[^\n]*", "", entry.group(0))
    # Static instruction counts from the pinned Rust compiler. The two
    # dot products and the triangular solve have different FMA chains.
    expected = {
        "fma.rn.f32": 3040,
        "sub.rn.f32": 224,
        "mul.rn.f32": 384,
        "add.rn.f32": 76,
        "rsqrt.approx.f32": 4,
        "shfl.sync.bfly": 12,
        "bar.sync": 28,
        "ld.global.v2.u32": 16,
        "st.global.v4": 36,
        "st.shared.v4.u32": 12,
    }
    check(
        all(body.count(k) == v for k, v in expected.items())
        and ".local " not in body
        and "mma.sync" not in body,
        "Unexpected fused_delta_prepare schedule",
    )
    entry = re.search(r"(?ms)^\.visible \.entry fused_delta_inline\(.*?^}", text)
    check(entry is not None, "Missing inline DeltaNet preparation")
    body = re.sub(r"//[^\n]*", "", entry.group(0))
    # Four scalar and 16 pairwise exponentials per thread. Also check
    # that the compiler did not spill arrays or leave a runtime call.
    expected.update(
        {
            "fma.rn.f32": 3100,
            "sub.rn.f32": 242,
            "mul.rn.f32": 404,
            "add.rn.f32": 96,
            "ex2.approx.ftz.f32": 20,
            "fma.rm.f32": 20,
        }
    )
    check(
        all(body.count(k) == v for k, v in expected.items())
        and not any(x in body for x in (".local ", "mma.sync", "call.", "__nv_expf")),
        "Unexpected inline decay or matmul schedule",
    )
    entry = re.search(r"(?ms)^\.visible \.entry fused_delta_panels\(.*?^}", text)
    check(entry is not None, "Missing DeltaNet key panels")
    body = re.sub(r"//[^\n]*", "", entry.group(0))
    # Same FP32 reductions. Read Q and K twice and transpose both RHSs
    # in 32-row groups. Only scratch traffic and barriers should change.
    expected.update(
        {
            "bar.sync": 15,
            "ld.global.v2.u32": 32,
            "st.shared.v4.u32": 28,
            "ld.shared.v4": 640,
        }
    )
    check(
        all(body.count(k) == v for k, v in expected.items())
        and not any(x in body for x in (".local ", "mma.sync", "call.", "__nv_expf")),
        "Unexpected four-panel DeltaNet schedule",
    )


def prefetch_ptx(text):
    # The final +0 is only applied when the last masked tile was skipped.
    # Removing it changes the sign on rows where FP32 underflowed to -0.
    for name in ("attend", "attend_tail", "attend_prefetch"):
        section = re.search(r"(?ms)^\.visible \.entry " + name + r"\(.*?^}", text)
        check(
            section is not None and section.group(0).count("add.rn.f32") == 120,
            "Missing signed-zero epilogue or changed reduction in " + name,
        )
    entry = re.search(r"(?ms)^\.visible \.entry attend_prefetch\(.*?^}", text)
    check(entry is not None, "Missing attend_prefetch")
    body = re.sub(r"//[^\n]*", "", entry.group(0))
    # Grouped input loads and one warp ballot are scheduled
    # around K=8 fragments. K=16 changes the final BF16 result.
    check(
        body.count("mma.sync.aligned.m16n8k8.row.col.f32.bf16.bf16.f32") == 512
        and body.count("mma.sync") == 512
        and body.count("vote.sync.ballot.b32") == 1
        and body.count("ld.global.v4.u32") == 64
        and body.count("ld.shared.v4.u32") == 48
        and body.count("st.shared.v4.u32") == 4
        and body.count("bar.sync") == 3
        and body.count("fma.rn.f32") == 128
        and ".local " not in body,
        "Unexpected reduction panels or shared storage in attend_prefetch",
    )
    # One distinct zero MMA in the empty initial panel. Each additional
    # panel uses eight distinct accumulators per 16-query group. Keep the
    # signed-zero additions and the original K=8 products on both tails.
    for name, h in (
        ("attend_sparse", 2),
        ("attend_sparse_tail", 2),
        ("attend_short_tail", 1),
    ):
        entry = re.search(r"(?ms)^\.visible \.entry " + name + r"\(.*?^}", text)
        check(entry is not None, "Missing " + name)
        body = re.sub(r"//[^\n]*", "", entry.group(0))
        check(
            body.count("mma.sync.aligned.m16n8k8.row.col.f32.bf16.bf16.f32")
            == 280 * h + 1
            and body.count("mma.sync") == 280 * h + 1
            and body.count("add.rn.f32") == 92 * h
            and body.count("vote.sync.ballot.b32") == 2
            and body.count("ld.global.v4.u32") == 64
            and body.count("ld.shared.v4.u32") == 24 * h + 1
            and body.count("st.shared.v4.u32") == 2 * h
            and body.count("bar.sync") == 3
            and body.count("fma.rn.f32") == 64 * h
            and ".local " not in body,
            "Changed masked-tile handling in " + name,
        )

    # 4 positions x 8 heads. A single warp OR skips 8-key
    # fragments. Each of the four scores now loads Q separately.
    entry = re.search(r"(?ms)^\.visible \.entry attend_grouped\(.*?^}", text)
    check(entry is not None, "Missing attend_grouped")
    body = re.sub(r"//[^\n]*", "", entry.group(0))
    check(
        body.count("mma.sync.aligned.m16n8k8.row.col.f32.bf16.bf16.f32")
        == body.count("mma.sync")
        == 561
        and body.count("add.rn.f32") == 184
        and body.count("fma.rn.f32") == 128
        and body.count("redux.sync.or.b32") == 1
        and "vote.sync" not in body
        and body.count("ld.global.v4.u32") == 64
        and body.count("ld.shared.v4.u32") == 152
        and body.count("st.shared.v4.u32") == 4
        and body.count("bar.sync") == 3
        and ".local " not in body,
        "Changed grouped sparse attention",
    )
    # The two value passes retain the same global loads and update
    # order. They fetch BF16 probabilities from shared memory twice.
    entry = re.search(r"(?ms)^\.visible \.entry attend_channels\(.*?^}", text)
    check(entry is not None, "Missing attend_channels")
    body = re.sub(r"//[^\n]*", "", entry.group(0))
    check(
        sorted(re.findall(r"(?m)^\.maxnreg (\d+)$", text))
        == ["128", "128", "168", "168", "168"]
        and ".maxnreg 168\n{" in body
        and body.count("mma.sync.aligned.m16n8k8.row.col.f32.bf16.bf16.f32")
        == body.count("mma.sync")
        == 562
        and body.count("add.rn.f32") == 184
        and body.count("fma.rn.f32") == 128
        and body.count("redux.sync.or.b32") == 1
        and "vote.sync" not in body
        and body.count("ld.global.v4.u32") == 64
        and body.count("ld.shared.v4.u32") == 168
        and body.count("st.shared.v4.u32") == 4
        and body.count("bar.sync") == 3
        and ".local " not in body,
        "Changed two-pass value schedule",
    )
    # The QK loop visits four 32-channel fragments per trip. With
    # two positions, loop over the four value fragments instead.
    # Count the emitted instructions, not their dynamic trip counts.
    for name, limit, rows, mmas, global_reads, shared_reads in (
        ("attend_bands", 168, 2, 434, 48, 104),
        ("attend_pairs", 128, 1, 168, 40, 70),
    ):
        entry = re.search(r"(?ms)^\.visible \.entry " + name + r"\(.*?^}", text)
        check(entry is not None, "Missing " + name)
        body = re.sub(r"//[^\n]*", "", entry.group(0))
        check(
            f".maxnreg {limit}\n{{" in body
            and f"scratch[{12800 * rows}]" in body
            and body.count("mma.sync.aligned.m16n8k8.row.col.f32.bf16.bf16.f32")
            == body.count("mma.sync")
            == mmas
            and body.count("add.rn.f32") == 92 * rows
            and body.count("fma.rn.f32") == 64 * rows
            and body.count("redux.sync.or.b32") == 1
            and "vote.sync" not in body
            and body.count("ld.global.v4.u32") == global_reads
            and body.count("ld.shared.v4.u32") == shared_reads
            and body.count("st.shared.v4.u32") == 2 * rows
            and body.count("bar.sync") == 3
            and ".local " not in body,
            "Changed grouped query tile " + name,
        )

    # Eight-key V uses one lane word per probability row and an
    # ordered walk over pairs of selection bits. Count static instructions.
    for name, limit, rows, mmas in (
        ("attend_bands8", 168, 2, 160),
        ("attend_pairs8", 128, 1, 88),
    ):
        entry = re.search(r"(?ms)^\.visible \.entry " + name + r"\(.*?^}", text)
        check(entry is not None, "Missing " + name)
        body = re.sub(r"//[^\n]*", "", entry.group(0))
        check(
            f".maxnreg {limit}\n{{" in body
            and f"scratch[{12800 * rows}]" in body
            and body.count("mma.sync.aligned.m16n8k8.row.col.f32.bf16.bf16.f32")
            == body.count("mma.sync")
            == mmas
            and body.count("add.rn.f32") == 92 * rows
            and body.count("fma.rn.f32") == 64 * rows
            and body.count("redux.sync.or.b32") == 1
            and body.count("popc.b32") == 1
            and "1431655765" in body
            and body.count("ld.global.v4.u32") == 18
            and body.count("ld.shared.v4.u32") == 36 * rows
            and body.count("ld.shared.u32") == 2 * rows
            and body.count("st.shared.u32") == 12 * rows
            and body.count("bar.sync") == 3
            and not any(
                op in body for op in ("vote.sync", ".local ", "st.shared.v4.u32")
            ),
            "Changed eight-key value tile " + name,
        )


def paired_ptx(text):
    part = re.search(r"(?ms)^\.visible \.entry query_transpose4\(.*?^}", text)
    check(part is not None, "Missing query_transpose4")
    body = re.sub(r"//[^\n]*", "", part.group(0))
    # 8 chunks x (Q, K0, K1) x 4 exchanges. Two head maxima each
    # require five additional shuffle reductions.
    check(
        body.count("mma.sync.aligned.m16n8k8.row.col.f32.bf16.bf16.f32")
        == body.count("mma.sync")
        == 32
        and body.count("shfl.sync.bfly.b32") == 106
        and body.count("ld.global.v4.u32") == 24
        and body.count("vote.sync.ballot") == 1
        and body.count("bar.sync") == 2
        and body.count("add.rn.f32") == 4
        and body.count("mul.rn.f32") == 8
        and not any(op in body for op in ("fma.", "mad.rn.", ".local ", "atom.")),
        "Changed compact QSA exchange, MMA sequence or mask",
    )
    # Two independent softmax rows share one set of K or V loads.
    for name in ("query_pairs", "value_pairs"):
        entry = re.search(r"(?ms)^\.visible \.entry " + name + r"\(.*?^}", text)
        check(entry is not None, f"Missing {name}")
        body = re.sub(r"//[^\n]*", "", entry.group(0))
        query = name == "query_pairs"
        check(
            body.count("mma.sync.aligned.m16n8k8.row.col.f32.bf16.bf16.f32") == 128
            and body.count("mma.sync") == 128
            and body.count("bar.sync") == 2
            and body.count("add.rn.f32") == (16 if query else 20)
            and body.count("mul.rn.f32") == (32 if query else 36)
            and body.count("ex2.approx.ftz.f32") == (0 if query else 18)
            and body.count("ld.global.v4.u32") == (0 if query else 32)
            and body.count("st.global.v4.f32") == (0 if query else 8)
            and not any(tag in body for tag in ("fma.", "mad.rn.", ".local ", "atom.")),
            "Changed causal tile operation order in " + name,
        )


def verify_ptx(text):
    paired_ptx(text)
    for name in (
        "verify8",
        "verify_leaves",
        "verify16",
        "carry16",
        "defer4",
        "defer8",
        "defer_flex",
        "defer_leaves",
    ):
        deferred = name.startswith("defer")
        entry = re.search(r"(?ms)^\.visible \.entry " + name + r"\(.*?^}", text)
        check(entry is not None, f"Missing {name}")
        body = re.sub(r"//[^\n]*", "", entry.group(0))
        # Four reduction bands. Keep the products and additions separate.
        check(
            body.count("ld.shared.v4.u32") == (24 if deferred else 16)
            and body.count("ld.global.cs.f32") == 32
            and body.count("bar.sync") == 1
            and body.count("shfl.sync") == 14
            and body.count("rsqrt.approx.f32") == 2
            and body.count("add.rn.f32") == (159 if deferred else 127)
            and body.count("mul.rn.f32") == (213 if deferred else 149)
            and (name != "carry16" or body.count("st.global.b32") == 35)
            and body.count("cvt.rn.bf16.f32") == 1
            and "fma." not in body
            and "mad.rn." not in body
            and ".local " not in body,
            f"Unexpected FP32 reduction, shared loads or local storage in {name}",
        )


def state_ptx(text):
    for name in ("batch_delta16_e8", "batch_delta4_e8"):
        entry = re.search(r"(?ms)^\.visible \.entry " + name + r"\(.*?^}", text)
        check(entry is not None, f"Missing {name}")
        body = re.sub(r"//[^\n]*", "", entry.group(0))
        # A replay has a separate rounding after both products and after
        # their sum. Preserve the output reduction and both layout barriers.
        check(
            body.count("ld.global.cs.v4") == 8
            and body.count("redux.sync") == 3
            and body.count("bar.sync") == 2
            and body.count("shfl.sync") == 14
            and body.count("mul.rn.f32") == 213
            and body.count("add.rn.f32") == 159
            and body.count("cvt.rn.bf16.f32") == 1
            and body.count("rsqrt.approx.f32") == 2
            and "fma." not in body
            and "mad.rn." not in body
            and ".f32x2" not in body
            and ".local " not in body,
            f"Unexpected FP32 operations or state layout in {name}",
        )


def state_sass(text, name):
    # Check the assembled instructions too. Vector PTX inputs have led to
    # contracted multiply-adds even when the PTX used separate operations.
    check(
        f"Function : {name}\n" in text
        and "FFMA" not in text
        and "FMUL" in text
        and "FADD" in text
        and text.count("BAR.SYNC") == (1 if name.startswith("defer") else 2)
        and "LDL" not in text
        and "STL" not in text,
        f"Unexpected DeltaNet instructions in {name}",
    )


def scan_ptx(text, heads=False, rows=False, start=False, flat=False):
    name = "delta_scan_heads" if heads else "delta_scan"
    if rows:
        name = "delta_scan_rows"
    if start:
        name = "delta_scan_start"
    if flat:
        name = "delta_scan_flat"
    entry = re.search(r"(?ms)^\.visible \.entry " + name + r"\(.*?^}", text)
    check(entry is not None, "Missing " + name)
    body = re.sub(r"//[^\n]*", "", entry.group(0))
    # Pinned LLVM emits one copy of each panel inside its runtime loop.
    # These counts catch changes in the 16/32 or 32/32 unrolling and the
    # separately rounded state epilogue. Order is checked on real data.
    instructions = {
        "fma.rn.f32": (32 if heads else 16) * 32 + 32 * 48,
        "mul.rn.f32": 32,
        "add.rn.f32": 64 + 16 + 32,  # K=64 dots add positive zero.
        "cvt.rn.bf16x2.f32": 8,
        "bar.sync": 3,
    }
    check(
        all(
            len(re.findall(rf"(?m)^\s*{re.escape(op)}\s", body)) == count
            for op, count in instructions.items()
        )
        and body.count("bar.red.and.pred") == int(start or flat)
        and not any(s in body for s in ("mma.sync", ".ftz", ".local ")),
        "Unexpected arithmetic, barriers or local storage in " + name,
    )


def narrow_bf_ptx(text):
    """Reject loss of round-to-nearest BF16 products and lane-local sums."""
    for name in (
        "qkv_d1",
        "attn_in_d1",
        "attn_out_d1",
        "attn_out_shared",
        "vattn_in_d1",
        "vattn_out_d1",
        "vattn_out_shared",
    ):
        entry = re.search(rf"(?ms)^\.visible \.entry {name}\(.*?^}}", text)
        check(entry is not None, f"Missing {name}")
        body = entry.group(0)
        products = 64 if name.endswith("in_d1") else 32
        check(
            body.count("fma.") == body.count("fma.rn.f32 ") == products
            and body.count("add.rn.f32") == 4
            and "mul.rn.f32" not in body
            and "fma.rn.ftz" not in body,
            f"Lost single rounding in {name}",
        )
    for i, n, products in (
        (24, 6, 384),
        (54, 8, 256),
        (68, 2, 64),
        (74, 4, 256),
        (84, 6, 384),
        (98, 8, 512),
    ):
        name = f"narrow_bf_{i}"
        entry = re.search(rf"(?ms)^\.visible \.entry {name}\(.*?^}}", text)
        check(entry is not None, f"Missing {name}")
        body = entry.group(0)
        distances = [
            int(k)
            for k in re.findall(
                r"shfl\.sync\.bfly\.b32 [^,]+,\s*[^,]+,\s*(\d+),\s*31,\s*0xffffffff;",
                body,
            )
        ]
        masks = [8, 8, 8, 8, 4, 4, 2, 1] if n >= 6 else [8, 4, 2, 1] * n
        outputs = 1 if n >= 6 else n
        check(
            body.count("fma.") == body.count("fma.rn.f32.bf16") == products
            and body.count("shfl.sync") == body.count("add.rn.f32") == len(masks)
            and distances == masks
            and body.count("cvt.rn.bf16.f32") == body.count("st.global.b16") == outputs
            and (
                n >= 6
                or (
                    "bra" not in body.split("shfl.sync", 1)[1]
                    and body.count("@wr st.global.b16") == n
                )
            )
            and not any(
                p in body for p in ("mma.sync", ".local ", ".ftz", "atom.", "bar.sync")
            ),
            f"Different BF16 reduction, product or store in {name}",
        )


def narrow_int8_ptx(text):
    for k in (2048, 4096):
        for n in range(1, 9):
            name = f"nq_{k}_{n}"
            part = re.search(rf"(?ms)^\.visible \.entry {name}\(.*?^}}", text)
            check(part is not None, f"Missing {name}")
            body = part.group(0)
            permute = (k, n) not in ((2048, 1), (4096, 2), (4096, 3))
            check(
                body.count("ld.global.L1::no_allocate.v4.u32") == 1
                and body.count("cvt.rn.bf16x2.f32") == body.count("fma.rn.f32x2") == 8
                and body.count("fma.rn.f32.bf16") == 16 * n
                and body.count("shfl.sync") >= 4 * n
                and body.count("prmt.b32") == 16 * int(permute)
                and not any(
                    s in body for s in ("mma.sync", ".local ", ".ftz", "atom.")
                ),
                f"Unexpected BF16 operand, scale or traversal in {name}",
            )


def dual_ptx(text):
    for k, widths in ((2048, range(2, 9)), (4096, (3, 5, 6))):
        for n in widths:
            name = f"dual_{k}_{n}"
            part = re.search(rf"(?ms)^\.visible \.entry {name}\(.*?^}}", text)
            check(part is not None, f"Missing {name}")
            body = part.group(0)
            check(
                "ld.global.L1::no_allocate.v4.u32" in body
                and "fma.rn.f32x2" in body
                and "cvt.rn.bf16x2.f32" in body
                and not any(s in body for s in ("mma.sync", ".local ", ".ftz"))
                and (
                    k == 4096
                    or all(f"0x47000000,{0x7404 | j << 4};" in body for j in range(4))
                ),
                f"Changed channel order or arithmetic in {name}",
            )


def vector_tile_loads(text):
    for family in ("vector", "column"):
        for side, count in (("up", 3), ("down", 4)):
            name = f"w3_{family}_tiles_{side}"
            part = re.search(rf"(?ms)^\.visible \.entry {name}\(.*?^}}", text)
            check(part is not None, f"Missing {name}")
            body = re.sub(r"//[^\n]*", "", part.group(0))
            check(
                body.count("ld.global.L1::no_allocate.v4.u32")
                == body.count("ld.global.L1::no_allocate.u64")
                == count
                and body.count("mma.sync.aligned")
                == (80 if family == "column" and side == "down" else 56)
                and body.count("cp.async.ca.shared") == 1
                and ".ftz" not in body,
                f"Unexpected code vector loads or accumulation path in {name}",
            )


def vector_activation_ptx(text):
    """Pin the reviewed SM121 vector inputs and the BF16 accumulation path."""
    for side in ("up", "down"):
        name = f"vector_tiled_{side}"
        part = re.search(rf"(?ms)^\.visible \.entry {name}\(.*?^}}", text)
        check(part is not None, f"Missing {name}")
        body = part.group(0)
        check(
            body.count("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32") == 32
            and body.count("ld.global.v4.u32") == 16
            and body.count("cvt.rn.bf16.f32") == 28
            and not any(token in body for token in (".local ", ".ftz", "atom.")),
            f"Changed BF16 vector inputs or accumulation in {name}",
        )


def vector_pair_tiles_ptx(text):
    for side in ("up", "down"):
        name = f"vzip_tiled_{side}"
        part = re.search(rf"(?ms)^\.visible \.entry {name}\(.*?^}}", text)
        check(part is not None, f"Missing {name}")
        body = part.group(0)
        check(
            body.count("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32") == 32
            and body.count("ld.global.v4.u32") == 8
            and body.count("ld.global.v2.u32") == 4
            and not any(tag in body for tag in (".local ", ".ftz", "atom.")),
            f"Unexpected pair or accumulator layout in {name}",
        )


def staged_prefill_ptx(text):
    """One pair book and two activation tiles, with no speculative reads."""
    for width, size in ((2, "short"), (4, "mid"), (8, "long")):
        for side in ("up", "down"):
            name = f"w3_staged_{size}_{side}"
            part = re.search(rf"(?ms)^\.visible \.entry {name}\(.*?^}}", text)
            check(part is not None, f"Missing {name}")
            body = re.sub(r"//[^\n]*", "", part.group(0))
            check(
                f".shared .align 128 .b8 staging[{4096 * width}]" in body
                and body.count("cp.async.ca.shared.global") == 1
                and body.count("cp.async.cg.shared.global") == 2
                and body.count("cp.async.commit_group") == 3
                and body.count("cp.async.wait_group 0;bar.sync 0;") == 1
                and body.count("ld.global.v4.u32") == 5
                and body.count("ldmatrix.sync.aligned.m8n8.x4.shared.b16") == 4 * width
                and body.count("mma.sync.aligned") == 8 * width
                and body.count("fma.rn.f32.f16 ") == body.count("0f80000000") == 64
                and body.count("mul.rn.f32x2") == body.count("cvt.rn.bf16x2.f32") == 32
                and ".ftz" not in body,
                f"Unexpected staging, fragment or multiplication path in {name}",
            )


def row_batch_ptx(text):
    """Require two K64 copies per K128 step and the original long MMA order."""
    for width in (96, 128):
        for family in ("exp", "w3"):
            for side in ("up", "down"):
                name = f"{family}_rows{width}_{side}"
                raw = re.search(rf"(?ms)^\.visible \.entry {name}\(.*?^}}", text)
                check(raw is not None, f"Missing {name}")
                body = re.sub(r"//[^\n]*", "", raw.group(0))
                # The BF16 reader loops over two half tiles. The cyclic
                # reader unrolls both to use constant codebook indices.
                unroll = 2 if family == "w3" else 1
                gate = int(side == "up")
                check(
                    f".shared .align 128 .b8 stage64[{256 * width}]" in body
                    and body.count("cp.async.ca.shared.global") == unroll - 1
                    and body.count("cp.async.cg.shared.global")
                    == (1 + unroll) * width // 32
                    and body.count("cp.async.commit_group") == 2 * unroll
                    and body.count("cp.async.wait_group 0;bar.sync 0;") == unroll
                    and body.count("ldmatrix.sync.aligned.m8n8.x4.shared.b16")
                    == width * unroll // 4
                    and body.count("mma.sync.aligned") == width * unroll // 2
                    and body.count("fma.rn.f32.f16 ") == (unroll - 1) * 64
                    and body.count("bar.sync 0;") == unroll + 2
                    and body.count("bar.warp.sync") == 0
                    and body.count("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16")
                    == width // 8
                    and body.count("@use_gate ld.global.u16") == 8 * gate
                    and body.count("ld.shared.v4.b32") == 1 + gate
                    and body.count("mul.rn.bf16x2") == 4 * gate
                    and body.count("st.global.v4.u32") == 1
                    and ".local " not in body
                    and ".ftz" not in body,
                    f"Unexpected expert row schedule in {name}",
                )


def fused_prefill_ptx(text):
    """Read the permutation once. Reuse the final K tile for stores."""
    for size, width in (("short", 2), ("mid", 4), ("long", 8)):
        for side in ("up", "down"):
            name = f"w3_fused_{size}_{side}"
            raw = re.search(rf"(?ms)^\.visible \.entry {name}\(.*?^}}", text)
            check(raw is not None, f"Missing {name}")
            body = re.sub(r"//[^\n]*", "", raw.group(0))
            gate = side == "up"
            check(
                f".shared .align 128 .b8 staging[{4096 * width}]" in body
                and body.count("cp.async.ca.shared.global") == 1
                and body.count("cp.async.cg.shared.global") == width
                and body.count("cp.async.commit_group") == 3
                and body.count("cp.async.wait_group 0;bar.sync 0;") == 1
                and body.count("ld.global.v4.u32") == 5
                and body.count("ldmatrix.sync.aligned.m8n8.x4.shared.b16") == 4 * width
                and body.count("mma.sync.aligned") == 8 * width
                and body.count("fma.rn.f32.f16 ") == body.count("0f80000000") == 64
                and body.count("mul.rn.f32x2") == 32
                and body.count("cvt.rn.bf16x2.f32") == 32 + 2 * width
                # A block barrier in each arm of a divergent gate branch
                # has distinct instruction addresses. Keep one rendezvous.
                and body.count("bar.sync 0;") == 3
                and body.count("@use_gate ld.global.u16") == 4 * width * int(gate)
                and body.count("@use_gate prmt.b32") == 2 * width * int(gate)
                and body.count("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16")
                == width
                and body.count("ld.shared.v4.b32") == 1 + int(gate)
                and body.count("mul.rn.bf16x2") == 4 * int(gate)
                and body.count("st.global.v4.u32") == 1
                and ".ftz" not in body
                and ".local " not in body,
                f"Unexpected fused W3 prompt path in {name}",
            )
    part = re.search(r"(?ms)^\.visible \.entry w3_fused_one_up\(.*?^}", text)
    check(
        part is not None
        and part.group(0).count("mul.rn.bf16x2") == 1
        and "mma.sync" not in part.group(0)
        and ".ftz" not in part.group(0),
        "Expected an independently rounded singleton gate",
    )


def prompt_heads_ptx(text):
    """Check both buffers and the exact MMA counts for the three Qwen4 layouts."""
    for name in ("prompt_heads", "prompt_heads_rows64", "prompt_heads_panels64"):
        entry = re.search(rf"(?ms)^\.visible \.entry {name}\(.*?^}}", text)
        check(entry is not None, f"Missing {name}")
        body = re.sub(r"//[^\n]*", "", entry.group(0))
        wide = name != "prompt_heads"
        size = 49152 if wide else 40960
        check(
            f".b8 projection[{size}]" in body
            and body.count("cp.async.cg.shared.global") == (12 if wide else 20)
            and body.count("cp.async.commit_group") == 2
            and body.count("cp.async.wait_group 0") == 1
            and body.count("cp.async.wait_group 1") == int(not wide)
            and body.count("bar.sync") == (1 if wide else 3)
            and body.count("ldmatrix.sync.aligned.m8n8.x4") == 20
            and body.count("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32") == 36
            and body.count("mul.rn.bf16x2") == 16
            and body.count("cvt.rn.bf16x2.f32") == 18
            and all(op not in body for op in (".local", ".ftz", "atom.", "fma.")),
            f"Changed projection pipeline in {name}",
        )


def prompt_gate_ptx(text):
    """Keep three streams per K64, one shared reduction and one BF16 rounding."""
    for name in ("prompt_gate", "prompt_rates", "prompt_decay"):
        entry = re.search(rf"(?ms)^\.visible \.entry {name}\(.*?^}}", text)
        check(entry is not None, f"Missing {name}")
        body = re.sub(r"//[^\n]*", "", entry.group(0))
        check(
            body.count("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32") == 32
            and body.count("st.shared.u64") == 4
            and body.count("ld.shared.u64") == 16
            and body.count("add.rn.f32x2") == 23
            and body.count("bar.sync") == 1
            and body.count("cvt.rn.bf16x2.f32") == 1
            and ".b8 partials[16384]" in body
            and all(op not in body for op in (".local", ".ftz", "atom.", "fma.")),
            f"Changed split or conversion in {name}",
        )
        if name == "prompt_decay":
            check(
                body.count("add.rn.f32 ") == 2 and body.count("mul.rn.f32 ") == 2,
                "Keep the compact decay tail in separate FP32 operations",
            )


def gated_expert_ptx(text):
    """Preserve both BF16 projections, SiLU lookup, product and shared exchange."""
    for layout in ("vectors", "narrow"):
        for mode in ("serial", "shared", "twin"):
            name = f"w3_{layout}_gate_{mode}"
            part = re.search(rf"(?ms)^\.visible \.entry {name}\(.*?^}}", text)
            check(part is not None, f"Missing {name}")
            body = re.sub(r"//[^\n]*", "", part.group(0))
            copies = 2 if mode == "twin" else 1
            shared = int(mode == "shared")
            narrow = layout == "narrow"
            check(
                body.count("ld.global.v4.u32") == 4 + 4 * narrow + copies
                and body.count("ld.global.b16") == 4 + 2 * copies
                and body.count("ld.shared.b32")
                == body.count("cvt.rn.bf16x2.f32")
                == 32 * copies
                and body.count("mul.rn.f32x2") == (32 if narrow else 64) * copies
                and body.count("fma.rn.f32.f16 ") == 64 * copies * narrow
                and body.count("mma.sync") == 8 * copies
                and body.count("cvt.rn.bf16.f32") == 12
                and body.count("mul.rn.f32 ") == body.count("st.global.b16") == 4
                and body.count("cp.async.ca.shared")
                == body.count("cp.async.wait_group")
                == 1
                and body.count("bar.sync") == 1 + shared
                and body.count("st.shared.v2.b32")
                == body.count("ld.shared.v2.b32")
                == shared
                and ".ftz" not in body
                and ".local " not in body,
                f"Unexpected {name} loads, synchronization or rounding",
            )
            if shared:
                check(
                    body.index("st.shared.v2.b32")
                    < body.rindex("bar.sync")
                    < body.index("ld.shared.v2.b32"),
                    "Gate exchange must have one common CTA barrier",
                )


def column_tiles_ptx(text):
    for name in ("w3_narrow_up", "w3_narrow_down"):
        part = re.search(rf"(?ms)^\.visible \.entry {name}\(.*?^}}", text)
        check(part is not None, f"Missing {name}")
        body = re.sub(r"//[^\n]*", "", part.group(0))
        check(
            body.count("ld.global.v4.u32") == 9
            and body.count("fma.rn.f32.f16 ") == body.count("0f80000000") == 64
            and body.count("ld.shared.b32")
            == body.count("mul.rn.f32x2")
            == body.count("cvt.rn.bf16x2.f32")
            == 32
            and body.count("cp.async.ca.shared")
            == body.count("cp.async.wait_group")
            == body.count("bar.sync")
            == 1
            and body.count("mma.sync") == 8
            and ".ftz" not in body,
            f"Unexpected W3 column products or MMA sequence in {name}",
        )

    # 1/2/4 fragments on up. On down, split 3- and 4-fragment jobs.
    for name, arms, fragments in (
        ("w3_column_tiles_up", 3, 7),
        ("w3_reuse_tiles_up", 3, 7),
        ("w3_column_tiles_down", 4, 10),
        # The 65-word route table adds 6- and 8-fragment arms.
        ("w3_broad_tiles_up", 5, 21),
        ("w3_broad_tiles_down", 6, 24),
    ):
        part = re.search(rf"(?ms)^\.visible \.entry {name}\(.*?^}}", text)
        check(part is not None, f"Missing {name}")
        body = re.sub(r"//[^\n]*", "", part.group(0))
        check(
            body.count("ld.global.L1::no_allocate.v4.u32")
            == body.count("ld.global.L1::no_allocate.u64")
            == arms
            and body.count("fma.rn.f32.f16 ") == body.count("0f80000000") == 64 * arms
            and body.count("ld.shared.b32")
            == body.count("mul.rn.f32x2")
            == body.count("cvt.rn.bf16x2.f32")
            == 32 * arms
            and body.count("cp.async.ca.shared") == 1
            and body.count("cp.async.wait_group") == body.count("bar.sync") == arms
            and body.count("mma.sync") == 8 * fragments
            and "ftz." not in body,
            f"Unexpected half-product, sign of zero or fragment schedule in {name}",
        )


def exchange_ptx(body, masks, name):
    # Each pair of selectors must pick opposite positions. The lane bit
    # used by the predicate is also the XOR distance used to send the value.
    chosen = re.findall(
        r"and\.b32 bits,%r\d+,(\d+); setp\.ne\.u32 hi,bits,0;\s*"
        r"selp\.b32 stay,(%r\d+),(%r\d+),hi; selp\.b32 send,\3,\2,hi;\s*"
        r"shfl\.sync\.bfly\.b32 recv,send,\1,31,0xffffffff;\s*"
        r"add\.rn\.f32 %r\d+,stay,recv;",
        body,
    )
    check(
        len(chosen) == body.count("shfl.sync.bfly.b32 recv")
        and sorted(int(mask) for mask, a, b in chosen if a != b) == sorted(masks),
        f"Unexpected exchange in {name}",
    )


def linked_shared_ptx(text):
    exchange = [16] * 8 + [8] * 4 + [4] * 2 + [2]
    for name, outputs, load, count in (
        ("linked_gate", 1, "ld.global.v8.b32", 32),
        ("linked_down", 2, "ld.global.v4.u32", 36),
    ):
        part = re.search(rf"(?ms)^\.visible \.entry {name}\(.*?^}}", text)
        check(part is not None, f"Missing {name}")
        body = re.sub(r"//[^\n]*", "", part.group(0))
        exchange_ptx(body, exchange * outputs, name)
        masks = (exchange + [1]) * outputs
        actual = re.findall(r"shfl\.sync\.bfly\.b32 [^,]+,\s*[^,]+,\s*(\d+)", body)
        check(
            body.count(load) == count
            and body.count("fma.rn.f32.bf16 ") == 512
            and body.count("shfl.sync") == body.count("add.rn.f32") == len(masks)
            and list(map(int, actual)) == masks
            and body.count("cvt.rn.bf16.f32") == outputs
            and body.count("st.global.b16") == 2
            and body.count("ld.global.b16") == int(outputs == 1)
            and not any(
                op in body
                for op in (
                    "fma.rn.f32 ",
                    "mul.rn.f32",
                    "mma.sync",
                    ".ftz",
                    "f32x2",
                    "ld.local",
                    "st.local",
                )
            ),
            f"Unexpected wide shared projection in {name}",
        )


def shared_down_ptx(text):
    for d in (1, 2, 4, 8, 16):
        name = f"shared_down_d{d}"
        part = re.search(rf"(?ms)^\.visible \.entry {name}\(.*?^}}", text)
        check(part is not None, f"Missing {name}")
        body = re.sub(r"//[^\n]*", "", part.group(0))
        exchanged = [
            16 >> i for i in range(d.bit_length() - 1) for _ in range(d >> (i + 1))
        ]
        exchange_ptx(body, exchanged * 2, name)
        masks = (exchanged + [16 >> i for i in range(d.bit_length() - 1, 5)]) * 2
        actual = re.findall(r"shfl\.sync\.bfly\.b32 [^,]+,\s*[^,]+,\s*(\d+)", body)
        check(
            body.count("ld.global.v4.u32") == 4 + 2 * d
            and body.count("fma.rn.f32 ") == 32 * d
            and body.count("add.rn.f32") == body.count("shfl.sync") == len(masks)
            and list(map(int, actual)) == masks
            and body.count("cvt.rn.bf16.f32") == body.count("st.global") == 2
            and not any(
                op in body for op in ("mul.rn.f32", "mma.sync", ".ftz", "f32x2")
            ),
            f"Unexpected weight loads, fused products or row reduction in {name}",
        )


def gate_kv_ptx(text):
    # Only width two loads both weight bands in a single iteration.
    for d in (1, 2, 4, 6, 8, 10, 12, 14, 16):
        name = f"gate_kv_d{d}"
        part = re.search(rf"(?ms)^\.visible \.entry {name}\(.*?^}}", text)
        check(part is not None, f"Missing {name}")
        body = re.sub(r"//[^\n]*", "", part.group(0))
        fmas = d * (64 if d == 2 else 32)
        shared = d in (4, 8, 16)
        if shared:
            masks = [
                16 >> i for i in range(d.bit_length() - 1) for _ in range(d >> (i + 1))
            ]
            exchange_ptx(body, masks, name)
            masks.extend([16 >> i for i in range(d.bit_length() - 1, 5)])
            actual = re.findall(r"shfl\.sync\.bfly\.b32 [^,]+,\s*[^,]+,\s*(\d+)", body)
            check(
                list(map(int, actual)) == masks, f"Unexpected reduction masks in {name}"
            )
        check(
            body.count("fma.rn.f32.bf16 ") == fmas * int(d not in (1, 14))
            and body.count("fma.rn.f32 ") == fmas * int(d in (1, 14))
            and body.count("shfl.sync")
            == body.count("add.rn.f32")
            == (len(masks) if shared else 5 * d)
            and body.count("cvt.rn.bf16.f32") == (1 if shared else d)
            and not any(x in body for x in ("mul.rn.f32", "f32x2", ".ftz", "mma.sync")),
            f"Unexpected FMA or reduction order in {name}",
        )


def prompt_mix_ptx(text):
    for width, multiplier in ((32, 1), (64, 2)):
        name = f"prompt_mix{width}"
        entry = re.search(r"(?ms)^\.visible \.entry " + name + r"\(.*?^}", text)
        check(entry is not None, f"Missing {name}")
        body = entry.group(0)
        check(
            body.count("cp.async.cg.shared.global") == 2 + 4 * multiplier
            and body.count("ldmatrix.sync.aligned.m8n8.x4.shared.b16")
            == 8 + 8 * multiplier
            and body.count("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32")
            == 32 * multiplier
            and body.count("cvt.rn.bf16x2.f32") == 20 * multiplier
            and body.count("mul.rn.bf16x2") == 16 * multiplier
            and body.count("st.global.b32") == 1 + 4 * multiplier
            and body.count("bar.sync") == 4
            and "fma." not in body
            and ".local " not in body
            and ".ftz" not in body,
            f"Unexpected prompt mixer rounding or tiling for {name}",
        )


def signed_vector_ptx(text):
    """Pin accesses and four MMA operations per 64 input columns."""
    variants = {
        ("sign128_23", "up"): (16, 2),
        ("sign128_31", "up"): (32, 1),
        ("radix84", "up"): (32, 2),
        ("sign128_23", "down"): (32, 2),
        ("sign128_31", "down"): (32, 1),
        ("radix84", "down"): (32, 2),
    }
    for (family, side), (mma, layout) in variants.items():
        name = f"{family}_vector_{side}"
        m = re.search(r"(?ms)^\.visible \.entry " + name + r"\(.*?^}", text)
        check(m is not None, f"Missing {name}")
        body = m.group(0)
        vectors = mma * (3 if family == "radix84" else 2) // 4 + 2 * int(layout == 1)
        check(
            body.count("ld.global.v4.u32") == vectors
            and body.count("ld.shared.v2.u32") == (0 if layout == 2 else mma)
            and body.count("ld.shared.v4.u32") == body.count("mma.sync") == mma
            and body.count("prmt.b32") == 8 * mma
            and body.count("bar.sync") == 1
            and all(k not in body for k in ("div.", "rem.", ".local ", ".ftz")),
            f"Unexpected lookup or routing instructions for {name}",
        )


def stripe84_ptx(text, *, dual=False, quint=False):
    """Stage scaled levels once. Keep integer tags and the same MMA loop."""
    family = "quint84" if quint else "dual84" if dual else "stripe84"
    if quint:
        match = re.search(r"(?ms)^\.visible \.entry quint84_pack\(.*?^}", text)
        check(
            match is not None
            and all(s not in match.group(0) for s in ("div.", "rem.", ".local ")),
            "Unexpected packet index division",
        )
    products = 4 if dual else 2
    suffixes = ("", "_token", "_batch", "_vector")
    if quint:
        suffixes += ("_digits", "_mul", "_pair16", "_pair8", "_pair16d", "_pair8d")
    for suffix in suffixes + (("_warp",) if dual else ()):
        warp = suffix == "_warp"
        for side in ("up", "down"):
            name = f"{family}{suffix}_{side}"
            match = re.search(r"(?ms)^\.visible \.entry " + name + r"\(.*?^}", text)
            check(match is not None, f"Missing {name}")
            body = match.group(0)
            packed = suffix.startswith("_pair")
            wide = suffix.startswith("_pair16")
            if quint:
                # A full K320 group has four bounded divisions after
                # the first, for each of the four words in one packet.
                calls = re.findall(r"mul\.hi\.u32\s+[^;]*, 51130564;", body)
                # Pinned LLVM already specializes one step in the packed
                # tag order. The direct-index routes do not do this.
                bounded = (
                    16
                    if suffix == "_mul"
                    else 0
                    if suffix in ("_digits", "_pair8d", "_pair16d")
                    else 4
                )
                check(
                    len(calls) == bounded,
                    f"Wrong digit extraction in {name}",
                )
            vectors = suffix == "_vector"
            mm = 32 if side == "down" or vectors else 16
            if quint:
                # The main loop issues one packet for five tiles. The
                # tail loads one each for the last two or three panels.
                tail = 3 if side == "down" else 2
                mm = 4 * (5 + tail)
                packets = 1 + tail
            else:
                packets = mm // 4
            check(
                body.count("mul.rn.bf16x2") == products
                and body.count("ld.global.v4.u32")
                == 1 + packets + (mm // 2 if vectors else 0)
                and body.count("st.shared.v4.u32")
                == (2 if dual and not warp and (not packed or wide) else 1)
                and body.count("st.shared.v2.u32") == int(packed and not wide)
                and body.count("bar.sync") == 1
                and body.count("ld.shared.v2.u32")
                == (mm if dual and not (warp or wide) else 0)
                and body.count("shfl.sync.idx.b32") == (2 * mm if warp else 0)
                and (
                    "[672]"
                    if warp
                    else "[928]"
                    if wide
                    else "[800]"
                    if dual
                    else "[2048]"
                )
                in body
                and body.count("ld.shared.v4.u32") == mm * (1 + int(wide))
                and body.count("mma.sync") == mm
                and body.count("prmt.b32") == (6 * mm if packed else 8 * mm + products)
                and body.rfind("mul.rn.bf16x2")
                < body.index("bar.sync")
                < body.index("mma.sync")
                and all(s not in body for s in ("rem.", "div.", ".local ", ".ftz")),
                f"Different one-byte scale or packed projection in {name}",
            )


def radix84_ptx(text):
    """Pin vector packet reads and the exact shared decoder for each entry."""
    check("switch_$_table_$_radix84" not in text, "Unexpected global digit table")
    for suffix in ("", "_batch", "_token"):
        for side in ("up", "down"):
            name = f"radix84{suffix}_{side}"
            match = re.search(r"(?ms)^\.visible \.entry " + name + r"\(.*?^}", text)
            check(match is not None, f"Missing {name}")
            body = match.group(0)
            token = suffix == "_token"
            fused = token and side == "down"
            mm = 32 if fused else 16
            check(
                body.count("ld.global.v4.u32") == mm // 4 + 2 * int(token and not fused)
                and body.count("ld.shared.v2.u32") == (0 if fused else mm)
                and body.count("ld.shared.v4.u32") == body.count("mma.sync") == mm
                and body.count("prmt.b32") == 8 * mm
                and body.count("bar.sync") == 1
                and all(w not in body for w in ("div.", "rem.", ".local ", ".ftz")),
                f"Unexpected packet reads or MMA sequence for {name}",
            )


def sign128_ptx(text):
    signed_vector_ptx(text)
    for bits in (23, 31, 32):
        for tail in ("", "_batch", "_stream", "_token"):
            if bits == 32 and tail in ("_stream", "_vector", "_token"):
                continue
            for side in ("up", "down"):
                name = f"sign128_{bits}{tail}_{side}"
                match = re.search(r"(?ms)^\.visible \.entry " + name + r"\(.*?^}", text)
                check(match is not None, f"Missing {name}")
                body = match.group(0)
                # Two-bit single-row down lookups get levels and masks in
                # one instruction. Every other entry needs both loads.
                fused = bits == 23 and tail == "_token" and side == "down"
                mm = body.count("mma.sync")
                check(
                    body.count("ld.shared.v2.u32") == (0 if fused else mm)
                    and body.count("ld.shared.v4.u32") == mm > 0
                    and body.count("bar.sync") == 1
                    and ".local " not in body
                    and ".ftz" not in body,
                    f"Unexpected signed lookup or MMA sequence for {name}",
                )


def exceptions_ptx(text):
    """Preserve MMA order while switching to eight panels for aligned tokens."""
    for cap in (320, 2048):
        for tail in ("", "_batch", "_token"):
            for side in ("up", "down"):
                name = f"sign128_31_fix{cap}{tail}_{side}"
                match = re.search(r"(?ms)^\.visible \.entry " + name + r"\(.*?^}", text)
                check(match is not None, f"Missing {name}")
                body = match.group(0)
                one = tail == "_token"
                n = 32 if one else 16
                predicated = one and (cap == 2048 or side == "down")
                check(
                    body.count("mma.sync")
                    == body.count("ld.shared.v4.u32")
                    == body.count("ld.shared.v2.u32")
                    == n
                    and body.count("ld.global.v4.u32") == n + (2 if one else 0)
                    and body.count("@take ld.global.v4.u32") == (n if predicated else 0)
                    and body.count("bar.sync") == 1
                    and ".local " not in body
                    and ".ftz" not in body,
                    f"Unexpected exception lookup or accumulation in {name}",
                )


def walsh_ptx(text):
    for bits in (25, 35, 40):
        for tail in ("", "_batch", "_stream", "_vector"):
            if bits == 40 and tail in ("_stream", "_vector"):
                continue
            for side in ("up", "down"):
                name = f"walsh{bits}{tail}_{side}"
                match = re.search(r"(?ms)^\.visible \.entry " + name + r"\(.*?^}", text)
                check(match is not None, f"Missing {name}")
                body = match.group(0)
                check(
                    body.count("ld.shared.v2.u32")
                    == body.count("ld.shared.v4.u32")
                    == body.count("mma.sync")
                    > 0
                    and body.count("bar.sync") == 1
                    and ".local " not in body
                    and ".ftz" not in body,
                    f"Unexpected Walsh lookup or MMA sequence for {name}",
                )


def lane_stream_ptx(text):
    # Streaming is only a load policy, one MMA sequence per panel.
    for bits in (25, 35):
        for side in ("up", "down"):
            for vectors in (False, True):
                family = "vector" if vectors else "stream"
                name = f"lane{bits}_{family}_{side}"
                entry = re.search(r"(?ms)^\.visible \.entry " + name + r"\(.*?^}", text)
                check(entry is not None, f"Missing {name}")
                body = entry.group(0)
                steps = 2 if vectors else 4 if bits == 35 and side == "up" else 8
                check(
                    body.count("ld.global.cs.u64")
                    == body.count("ld.global.cs.u16")
                    == steps
                    and body.count("ld.global.cs.u32") == steps * int(bits == 35)
                    and body.count("ld.shared.v2.u32") == 4 * steps * int(bits == 25)
                    and body.count("ld.shared.v4.u32") == 4 * steps * int(bits == 35)
                    and (not vectors or body.count("ld.global.v4.u32") == 4)
                    and body.count("bar.sync") == 1
                    and body.count("mma.sync") == 4 * steps
                    # Each mapped lane stores two independent positions
                    # of 16 output rows. Scalar lanes only store the first.
                    and body.count("cvt.rn.bf16.f32") == (4 if vectors else 2)
                    and (not vectors or body.count("st.global.b16") == 4)
                    and ".local " not in body
                    and ".ftz" not in body,
                    f"Unexpected adaptive table or MMA sequence for {name}",
                )


def pair_ptx(text):
    def get(name):
        entry = re.search(r"(?ms)^\.visible \.entry " + name + r"\(.*?^}", text)
        check(entry is not None, f"Missing {name}")
        body = entry.group(0)
        check(
            body.count("bar.sync") == 1
            and ".ftz" not in body
            and ".local " not in body
            and "fma." not in body,
            f"Unexpected barriers, precision or spills for {name}",
        )
        return body

    for bits in (25, 35, 40):
        if bits != 40:
            name = f"pair{bits}_assign"
            body = get(name)
            check(
                body.count("add.rn.f32") == 16
                and body.count("mul.rn.f32") == 8
                and body.count("shfl.sync.down") == 8,
                f"Unexpected pair distance or tie reduction for {name}",
            )
        for batch in ("", "batch_"):
            for side in ("up", "down"):
                name = f"pair{bits}_{batch}{side}"
                body = get(name)
                steps = 4 if batch or bits == 40 or (bits == 35 and side == "up") else 8
                check(
                    body.count("ld.global.cs.u64")
                    == body.count("ld.global.cs.u16")
                    == steps * int(bits != 40)
                    and body.count("ld.global.cs.u32") == steps * int(bits == 35)
                    and body.count("ld.global.v4.u32") == steps * int(bits == 40)
                    and body.count("ld.shared.u32") == steps * 16
                    and body.count("mma.sync") == steps * 4
                    and body.count("cvt.rn.bf16.f32")
                    == (4 if batch else (6 if bits == 40 else 2)),
                    f"Changed pair lookup or BF16 MMA for {name}",
                )


def mixed_panel_ptx(text):
    # One unrolled 128-column group. Four channels need twice as many
    # weight expansions. With one 16-row stripe the number of accumulators
    # stays constant. With two stripes it doubles.
    for k in (2048, 4096):
        paths = [("paired", 32), ("mixed", 32), ("mixed", 128), ("quad", 128)]
        if k == 2048:
            paths.append(("query", 128))
        for kind, width in paths:
            name = f"panel_i8_{kind}_{k}_{width}"
            part = re.search(rf"(?ms)^\.visible \.entry {name}\(.*?^}}", text)
            check(part is not None, f"Missing {name}")
            body = part.group(0)
            direct = kind != "paired"
            reuse = 2 if kind == "quad" and k == 2048 else 1
            expand = 16 if kind in ("quad", "query") else 8
            if direct:
                exchange_ptx(body, [8, 8, 8, 8, 4, 4, 2] * (8 * reuse), name)
                check(
                    body.count("shfl.sync.bfly.b32")
                    == body.count("add.rn.f32")
                    == 64 * reuse
                    and body.count("@write st.global.b16") == 8 * reuse
                    and "bra" not in body.split("shfl.sync", 1)[1],
                    "Changed mixed panel store or branch",
                )
            check(
                body.count("fma.rn.f32.bf16") == 512 * reuse * int(direct)
                and body.count("fma.rn.f32x2") == expand + 256 * int(not direct)
                and body.count("shfl.sync") == (64 * reuse if direct else 256)
                and body.count("st.global.b16") == (8 * reuse if direct else 64)
                and ".ftz" not in body
                and "mma.sync" not in body,
                f"Unexpected BF16 operand or accumulator path in {name}",
            )


def byte_ptx(text):
    for k in (2048, 4096):
        for n in range(1, 9):
            name = f"byte_{k}_{n}"
            part = re.search(rf"(?ms)^\.visible \.entry {name}\(.*?^}}", text)
            check(part is not None, f"Missing {name}")
            body = part.group(0)
            check(
                all(f"0x47000000,{0x7404 | j << 4};" in body for j in range(4))
                and "fma.rn.f32x2" in body
                and "cvt.rn.bf16x2.f32" in body
                and "mma.sync" not in body,
                f"Unexpected dequantization or accumulation in {name}",
            )


def table_fit_ptx(text):
    for prefix in ("trellis", "trellis2"):
        for suffix in ("first", "pos", "neg"):
            name = prefix + "_" + suffix
            entry = re.search(rf"(?ms)^\.visible \.entry {name}\(.*?^}}", text)
            check(entry is not None, f"Missing {name}")
            body = entry.group(0)
            first = suffix == "first"
            check(
                all(
                    op in body
                    for op in (
                        "mul.rn.f32",
                        "add.rn.f32",
                        "div.rn.f32",
                        "cvt.rn.f16.f32",
                        "cvt.rn.bf16.f32",
                    )
                )
                and body.count("shfl.sync.idx.b32") >= (31 if first else 47)
                and body.count("sqrt.rn.f32") == (0 if first else 1)
                and all(
                    op not in body
                    for op in ("fma.", "ftz.", "rcp.approx", "sqrt.approx")
                ),
                f"Changed PLE scale reduction or rounding in {name}",
            )


def choice_ptx(text):
    for name, read, write in (
        ("zmax_tile256", "ld.global.v4.u32", "st.global.b32"),
        ("zmax_row970", "ld.global.b32", "st.global.b64"),
    ):
        m = re.search(r"(?ms)^\.visible \.entry " + name + r"\(.*?^}", text)
        check(m is not None, "Missing exact choice path")
        body = m.group()
        check(
            all(s in body for s in (read, write, "redux.sync.max.u32"))
            and not any(
                s in body
                for s in (
                    "bar.sync",
                    "ld.local",
                    "st.local",
                    "atom.",
                    ".f32",
                    "call.uni",
                )
            ),
            "Unexpected full-vocabulary BF16 choice",
        )


def dflux_ptx(text):
    window = re.search(r"(?ms)^\.visible \.entry dflux_window8\(.*?^}", text)
    check(
        window is not None
        and "shfl.sync.idx.b32" in window.group(0)
        and all(x not in window.group(0) for x in ("bar.sync", "ld.local", "st.local")),
        "Unexpected DFlux window path",
    )
    entry = re.search(r"(?ms)^\.visible \.entry residual_path7\(.*?^}", text)
    check(entry is not None, "Missing DFlux correction")
    body = entry.group(0)
    check(
        all(
            x in body
            for x in ("add.rn.f32", "redux.sync.min.u32", "redux.sync.max.u32")
        )
        and all(
            x not in body for x in ("ftz.", "fma.", "bar.sync", "ld.local", "st.local")
        ),
        "Unexpected DFlux correction path",
    )


def panel_fit_ptx(text):
    for name in ("panel_fit2", "panel_fit3", "panel_rank2", "panel_rank3"):
        entry = re.search(rf"(?ms)^\.visible \.entry {name}\(.*?^}}", text)
        check(entry is not None, f"Missing {name}")
        body = entry.group(0)
        fit = name.startswith("panel_fit")
        required = ("cvt.rn.bf16.f32", "mul.rn.f32", "add.rn.f32")
        if fit:
            required += ("div.rn.f32", "cvt.rn.f16.f32")
        check(
            all(k in body for k in required)
            and body.count("shfl.sync.idx.b32") >= (31 if fit else 6)
            and all(k not in body for k in ("fma.", "ftz.", "rcp.approx")),
            f"Unexpected expert fit rounding or reduction in {name}",
        )


def survivor_ptx(text):
    for name in EXPECTED[LOWBIT]:
        if not name.startswith("survivor_"):
            continue
        entry = re.search(rf"(?ms)^\.visible \.entry {name}\(.*?^}}", text)
        check(entry is not None, f"Missing {name}")
        body = entry.group(0)
        check(
            "mul.rn.f32" in body
            and "vote.sync.ballot.b32" in body
            and body.count("shfl.sync.idx.b32") == body.count("0x100f,0xffffffff") > 0
            and all(k not in body for k in ("fma.", "ftz.")),
            f"Unexpected rounding, lane exchange in {name}",
        )


def eight_channel_ptx(text):
    """Check static unrolling, mixed FP32 products and the final shuffle tree."""
    for name, groups, fma, v8, v4, permutes in (
        ("bf16_compact_in128", 2, 4096, 64, 0, 96),
        ("bf16_compact_out128", 1, 4096, 64, 0, 256),
        ("bf16_prepared_in128", 1, 512, 8, 4, 0),
        ("vocab_prepared_d128", 2, 2048, 32, 8, 0),
        ("bf16_prepared_out128", 1, 512, 0, 20, 0),
    ):
        entry = re.search(rf"(?ms)^\.visible \.entry {name}\(.*?^}}", text)
        check(entry is not None, f"Missing {name}")
        body = entry.group(0)
        outputs = 8 * groups
        exchange_ptx(body, [8, 8, 8, 8, 4, 4, 2] * outputs, name)
        check(
            body.count("ld.global.v8.b32") == v8
            and body.count("ld.global.v4.u32") == v4
            and body.count("prmt.b32") == permutes
            and body.count("fma.rn.f32.bf16") == fma
            and body.count("shfl.sync.bfly.b32")
            == body.count("add.rn.f32")
            == 8 * outputs
            and body.count("cvt.rn.bf16.f32")
            == body.count("@wr st.global.b16")
            == outputs
            and "bra" not in body.split("shfl.sync.bfly", 1)[-1]
            and all(
                op not in body
                for op in ("fma.rn.f32x2", "ftz.", "bar.sync", "ld.local", "st.local")
            ),
            f"Unexpected channel grouping or reduction in {name}",
        )


def linked_bf16_ptx(text):
    # Channels per half warp, 16-row groups, unrolled half tiles, opcode.
    for name, c, g, u, mixed in (
        ("bf16_in128", 2, 2, 2, True),
        ("bf16_out128", 2, 2, 2, True),
    ):
        entry = re.search(rf"(?ms)^\.visible \.entry {name}\(.*?^}}", text)
        check(entry is not None, f"Missing {name}")
        body = entry.group(0)
        outputs = 2 * c * g
        exchange_ptx(body, [8, 8, 8, 8, 4, 4, 2] * outputs, name)
        check(
            body.count("ld.global.v8.b32") == 32 * g * u
            and body.count("prmt.b32") == 24 * c * u
            and body.count("fma.rn.f32.bf16") == (512 * c * g * u if mixed else 0)
            and body.count("fma.rn.f32x2") == (0 if mixed else 256 * c * g * u)
            and body.count("shfl.sync.bfly.b32")
            == body.count("add.rn.f32")
            == 8 * outputs
            and body.count("cvt.rn.bf16.f32")
            == body.count("@wr st.global.b16")
            == outputs
            and "bra" not in body.split("shfl.sync.bfly", 1)[-1]
            and all(
                op not in body for op in ("ftz.", "bar.sync", "ld.local", "st.local")
            ),
            f"Wrong exponent restoration or reduction in {name}",
        )


def screen_ptx(text):
    name = "vocab12_d128"
    entry = re.search(r"(?ms)^\.visible \.entry vocab12_d128\(.*?^}", text)
    check(entry is not None, "Missing lossless 128-row vocabulary projection")
    body = entry.group(0)
    exchange_ptx(body, [8] * 64 + [4] * 32 + [2] * 16 + [1] * 8, name)
    check(
        body.count("prmt.b32") == 16
        and body.count("ld.global.v8.b32") == 16
        and body.count("fma.rn.f32.bf16") == 1024
        and body.count("fma.rn.f32x2") == 0
        and body.count("shfl.sync.bfly.b32") == body.count("add.rn.f32") == 120
        and body.count("cvt.rn.bf16.f32") == body.count("st.global.b16") == 8
        and "bra" not in body.split("shfl.sync", 1)[-1]
        and all(op not in body for op in ("ftz.", "bar.sync", "ld.local", "st.local")),
        "Incorrect BF16 restoration or reduction in vocab12_d128",
    )

    lossless = re.search(r"(?ms)^\.visible \.entry vocab12_d32\(.*?^}", text)
    check(lossless is not None, "Missing lossless 32-row vocabulary projection")
    body = lossless.group(0)
    exchange_ptx(body, [8] * 32 + [4] * 16 + [2] * 8 + [1] * 4, "vocab12_d32")
    check(
        body.count("prmt.b32") == 8
        and body.count("ld.global.v8.b32") == 16
        and body.count("fma.rn.f32.bf16") == 512
        and "fma.rn.f32x2" not in body
        and body.count("shfl.sync.bfly.b32") == body.count("add.rn.f32") == 60
        and body.count("cvt.rn.bf16.f32") == body.count("st.global.b16") == 4
        and "bra" not in body.split("shfl.sync", 1)[-1]
        and all(op not in body for op in ("ftz.", "bar.sync", "ld.local", "st.local")),
        "Incorrect BF16 restoration or reduction in vocab12_d32",
    )
    for width in (32, 128):
        name = f"vocab4_d{width}"
        entry = re.search(rf"(?ms)^\.visible \.entry {name}\(.*?^}}", text)
        check(entry is not None, f"Missing {name}")
        body = entry.group(0)
        exchange_ptx(body, [8, 8, 8, 8, 4, 4, 2] * 16, name)
        check(
            body.count("ld.global.v8.b32") == 16
            and body.count("fma.rn.f32x2") == (528 if width == 32 else 16)
            and body.count("fma.rn.f32.bf16") == (0 if width == 32 else 1024)
            and body.count("mul.rn.f32x2") == body.count("cvt.rn.bf16x2.f32") == 16
            and body.count("shfl.sync.bfly.b32") == body.count("add.rn.f32") == 128
            and body.count("cvt.rn.bf16.f32")
            == body.count("@write st.global.b16")
            == 16
            and "bra" not in body.split("shfl.sync", 1)[-1]
            and all(
                op not in body for op in ("ftz.", "bar.sync", "ld.local", "st.local")
            ),
            f"Wrong arithmetic, load width or reduction in {name}",
        )
    for width in (2, 4, 8):
        name = f"native_head{width}"
        entry = re.search(rf"(?ms)^\.visible \.entry {name}\(.*?^}}", text)
        check(entry is not None, f"Missing {name}")
        body = entry.group(0)
        check(
            body.count("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32") >= 4
            and "prmt.b32" in body
            and "fma.rn.f32 " in body
            and all(
                s not in body for s in ("ftz.", "ld.local", "st.local", "bar.sync")
            ),
            f"Unexpected native projection in {name}",
        )
    for name in ("vocab4_seed", "vocab4_score"):
        entry = re.search(rf"(?ms)^\.visible \.entry {name}\(.*?^}}", text)
        check(entry is not None, f"Missing {name}")
        body = entry.group(0)
        check(
            body.count("shfl.sync.bfly.b32") == 4
            and "cvt.rn.bf16x2.f32" in body
            and "fma.rn.f32x2" in body
            and "fma.rn.f32 " in body
            and all(
                op not in body for op in ("ftz.", "bar.sync", "ld.local", "st.local")
            ),
            f"Unexpected affine head arithmetic in {name}",
        )
    for width in (16, 32):
        name = f"screen{width}"
        entry = re.search(rf"(?ms)^\.visible \.entry {name}\(.*?^}}", text)
        check(entry is not None, f"Missing {name}")
        body = entry.group(0)
        check(
            "f32x2" not in body
            and "fma." not in body
            and body.count("add.rn.f32 ") >= 2 * width
            and body.count("mul.rn.f32 ") >= 2 * width
            and body.count("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32")
            >= width // 2,
            f"Unexpected W4 arithmetic in {name}",
        )


def recompile(root, relative):
    with tempfile.TemporaryDirectory() as folder:
        dest = Path(folder) / root.name
        (dest / relative.parent).mkdir(parents=True)
        for name in ("Cargo.toml", "Cargo.lock", "compile.sh"):
            shutil.copyfile(root / name, dest / name)
        shutil.copytree(root / "src", dest / "src")
        subprocess.run(
            ["bash", "compile.sh"],
            check=True,
            cwd=dest,
            env={**os.environ, "CARGO_NET_OFFLINE": "true"},
        )
        check(
            (dest / relative).read_bytes() == (root / relative).read_bytes(),
            f"Rebuilt PTX differs in {root.name}",
        )
        if root.name == LOWBIT:
            usage = subprocess.check_output(
                ["cuobjdump", "--dump-resource-usage", "target/check.cubin"],
                cwd=dest,
                text=True,
            )
            for name in EXPECTED[LOWBIT]:
                if name.startswith(
                    ("survivor_", "panel_fit", "panel_rank", "trellis2_")
                ):
                    item = re.search(
                        rf"(?m)^ *Function {name}:\n *REG:\d+ STACK:0 SHARED:0 LOCAL:0 ",
                        usage,
                    )
                    check(
                        item is not None,
                        f"Nonzero stack, shared or local storage for {name}",
                    )
            for d in (16, 32):
                text = subprocess.check_output(
                    [
                        "cuobjdump",
                        "--dump-sass",
                        "-fun",
                        f"screen{d}",
                        "target/check.cubin",
                    ],
                    cwd=dest,
                    text=True,
                )
                screen_sass(text, d)
        elif root.name == ATTENTION:
            for name in (
                "batch_delta16_e8",
                "batch_delta4_e8",
                "defer4",
                "defer8",
                "defer_flex",
                "defer_leaves",
            ):
                text = subprocess.check_output(
                    ["cuobjdump", "--dump-sass", "-fun", name, "target/check.cubin"],
                    cwd=dest,
                    text=True,
                )
                state_sass(text, name)


def package(root, source):
    verify_build(root, source)
    verify_extras(root)
    variant = root / "build/torch-cuda"
    verify_api(
        root.name,
        json.loads((variant / "metadata.json").read_text()),
        json.loads((variant / "symbols.json").read_text()),
    )


def run(names, *, build=False, compile_again=False):
    for name in names:
        root = BASE / name
        source = root / "torch-ext" / name.replace("-", "_")
        ptx = source / "device.ptx"
        config(root)
        check(
            signatures(ptx.read_text()) == EXPECTED[name],
            f"Unexpected CUDA ABI in {name}",
        )
        if name == ATTENTION:
            scan_ptx(ptx.read_text())
            scan_ptx(ptx.read_text(), heads=True)
            scan_ptx(ptx.read_text(), rows=True)
            scan_ptx(ptx.read_text(), start=True)
            scan_ptx(ptx.read_text(), flat=True)
            verify_ptx(ptx.read_text())
            state_ptx(ptx.read_text())
            fused_prepare_ptx(ptx.read_text())
            rates_ptx(ptx.read_text())
            rates_ptx(ptx.read_text(), "prefill_rates_rows")
            prefetch_ptx(ptx.read_text())
        if name == LOWBIT:
            linked_bf16_ptx(ptx.read_text())
            eight_channel_ptx(ptx.read_text())
            screen_ptx(ptx.read_text())
            survivor_ptx(ptx.read_text())
            mixed_panel_ptx(ptx.read_text())
            prompt_mix_ptx(ptx.read_text())
            lane_stream_ptx(ptx.read_text())
            walsh_ptx(ptx.read_text())
            sign128_ptx(ptx.read_text())
            radix84_ptx(ptx.read_text())
            stripe84_ptx(ptx.read_text())
            stripe84_ptx(ptx.read_text(), dual=True)
            stripe84_ptx(ptx.read_text(), dual=True, quint=True)
            exceptions_ptx(ptx.read_text())
            pair_ptx(ptx.read_text())
            gate_kv_ptx(ptx.read_text())
            shared_down_ptx(ptx.read_text())
            linked_shared_ptx(ptx.read_text())
            column_tiles_ptx(ptx.read_text())
            gated_expert_ptx(ptx.read_text())
            prompt_heads_ptx(ptx.read_text())
            prompt_gate_ptx(ptx.read_text())
            staged_prefill_ptx(ptx.read_text())
            fused_prefill_ptx(ptx.read_text())
            row_batch_ptx(ptx.read_text())
            vector_pair_tiles_ptx(ptx.read_text())
            vector_activation_ptx(ptx.read_text())
            vector_tile_loads(ptx.read_text())
            panel_fit_ptx(ptx.read_text())
            dflux_ptx(ptx.read_text())
            choice_ptx(ptx.read_text())
            table_fit_ptx(ptx.read_text())
            byte_ptx(ptx.read_text())
            dual_ptx(ptx.read_text())
            narrow_bf_ptx(ptx.read_text())
            narrow_int8_ptx(ptx.read_text())
        if build:
            package(root, source)
        if compile_again:
            recompile(root, ptx.relative_to(root))
        print(
            name,
            len(EXPECTED[name]),
            hashlib.sha256(ptx.read_bytes()).hexdigest(),
            flush=True,
        )

    if build and set(names) == set(EXPECTED):
        root = BASE / RMS
        package(root, root / "torch-ext" / RMS.replace("-", "_"))
        print(f"Checked {RMS} (Triton) and all three PTX packages")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--build", action="store_true", help="Inspect local HF packages"
    )
    parser.add_argument(
        "--recompile",
        action="store_true",
        help="Use a fresh, offline Cargo target directory",
    )
    parser.add_argument("--only", choices=tuple(EXPECTED))
    args = parser.parse_args()
    run(
        [args.only] if args.only else EXPECTED,
        build=args.build,
        compile_again=args.recompile,
    )
