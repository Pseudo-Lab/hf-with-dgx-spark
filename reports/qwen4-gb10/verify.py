"""Recompute the published aggregate checks without CUDA, model weights or network access."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

DATA = Path(__file__).resolve().parent / "gb10-01"
BASE = Path(__file__).resolve().parents[2] / "kernels"
ATTENTION = BASE / "gb10-qwen4-attention"
LOWBIT = BASE / "gb10-qwen4-lowbit"
# A fixed list is intentional. Losing an expected report must fail this command.
CHECKS = (
    (BASE.parent / "docs", "check_hf_patches.py", None),
    (BASE.parent / "docs", "check_f32x2.py", None),
    (BASE.parent / "docs", "check_hf_graph_records.py", None),
    (BASE.parent / "docs", "test_hf_graph_records.py", None),
    (BASE.parent / "docs", "check_hf_output_records.py", None),
    (BASE.parent / "docs", "test_hf_output_records.py", None),
    (
        BASE.parent / "docs",
        "check_hf_benchmark.py",
        "--git",
        "--h16",
        "--replay",
        "--snapshot",
    ),
    (BASE.parent / "docs", "test_hf_patches.py", None),
    (BASE.parent / "docs", "check_hf_arch_matrix.py", "--git"),
    (BASE.parent / "docs", "check_hf_benchmark.py", "--git"),
    (BASE.parent / "docs", "check_hf_benchmark.py", "--git", "--projections"),
    (BASE.parent / "docs", "check_hf_benchmark.py", "--git", "--hub-format"),
    (BASE.parent / "docs", "check_hf_benchmark.py", "--git", "--panels"),
    (BASE.parent / "docs", "check_hf_benchmark.py", "--git", "--mixers", "--replay"),
    (BASE.parent / "docs", "check_hf_benchmark.py", "--git", "--h16", "--replay"),
    (BASE.parent / "docs", "check_hf_benchmark.py", "--git", "--panels", "--replay"),
    (
        BASE.parent / "docs",
        "check_hf_benchmark.py",
        "--git",
        "--panels",
        "--hub-format",
    ),
    (BASE.parent / "docs", "check_hf_benchmark.py", "--git", "--vectors"),
    (
        BASE.parent / "docs",
        "check_hf_benchmark.py",
        "--git",
        "--vectors",
        "--hub-format",
    ),
    (BASE.parent / "docs", "check_hf_benchmark.py", "--git", "--attention"),
    (
        BASE.parent / "docs",
        "check_hf_benchmark.py",
        "--git",
        "--attention",
        "--hub-format",
    ),
    (BASE.parent / "docs", "test_hf_benchmark.py", None),
    (BASE.parent / "docs", "test_hf_snapshot.py", None),
    (BASE.parent / "docs", "test_hf_layer.py", None),
    (BASE.parent / "docs", "check_hf_layer.py", "--git"),
    (BASE.parent / "docs", "check_hf_fallback.py", "--git"),
    (BASE.parent / "docs", "test_hf_fallback.py", None),
    (ATTENTION, "summarize.py", None),
    (LOWBIT, "summarize.py", "--git"),
    (LOWBIT, "limits_check.py", None),
    (LOWBIT, "trace_check.py", "--sources"),
    (LOWBIT, "factor_chart.py", None),
    (LOWBIT, "quant_compare.py", "--git"),
    (LOWBIT, "operator_summary.py", "--git"),
    (LOWBIT, "nv_payload.py", None),
    (LOWBIT, "velo_payload.py", None),
    (LOWBIT, "community_summary.py", "--sources"),
    (LOWBIT, "accelerated_summary.py", "--git"),
    (LOWBIT, "matchup.py", "--git"),
    (LOWBIT, "matchup_tables.py", None),
    (LOWBIT, "final_summary.py", "--git"),
    (LOWBIT, "stock_repeat.py", "--git"),
    (LOWBIT, "front_check.py", "--git"),
    (LOWBIT, "qsa_check.py", "--git"),
    (LOWBIT, "retrieval_check.py", "--git"),
    (LOWBIT, "rounding_check.py", "--git"),
    (LOWBIT, "head_check.py", "--git"),
    (LOWBIT, "lane_check.py", "--git"),
    (LOWBIT, "lane_check.py", "--git", str(DATA / "channels")),
    (LOWBIT, "tile_check.py", "--git"),
    (LOWBIT, "prompt_check.py", "--git"),
    (LOWBIT, "search_check.py", "--git"),
    (LOWBIT, "expert_tiles_check.py", "--git"),
    (LOWBIT, "expert_check.py", "--git"),
    (LOWBIT, "expert_tiles_check.py", "--git", str(DATA / "escape-tiles")),
    (LOWBIT, "velo_score.py", None),
    (LOWBIT, "expert_check.py", "--git", "--wide"),
    (LOWBIT, "public_panel.py", None),
    (LOWBIT, "head_check.py", "--git", "--grouped"),
    (LOWBIT, "qkv_check.py", "--git"),
    (LOWBIT, "rollback_check.py", "--git"),
    (LOWBIT, "qkv_check.py", "--git", str(DATA / "qkv/vector")),
    (LOWBIT, "gate_check.py", "--git"),
    (LOWBIT, "gate_check.py", "--git", "--steady"),
    (LOWBIT, "external_summary.py", None, "--complete"),
    (LOWBIT, "paired.py", "--git"),
    (LOWBIT, "answer_effects.py", "--git"),
    (LOWBIT, "answer_changes.py", None),
    (LOWBIT, "expert_check.py", "--git", "--head-qkv"),
    (LOWBIT, "expert_check.py", "--git", "--gate-kv"),
    (LOWBIT, "response_check.py", "--git", "--complete"),
    (LOWBIT, "answer_time.py", "--git"),
    (LOWBIT, "rust_check.py", "--git"),
    (LOWBIT, "attention_tiles_check.py", "--git"),
    (LOWBIT, "attention_tiles_check.py", "--git", "--steady"),
    (LOWBIT, "expert_check.py", "--git", "--attn-proj"),
    (LOWBIT, "kernel_time_check.py", "--git"),
    (LOWBIT, "kernel_time_chart.py", None),
    (BASE.parent / "experiments/krew-oxide-gated", "audit.py", "--git"),
    (BASE.parent / "experiments/krew-oxide-gated", "test_audit.py", None),
    (BASE.parent / "experiments/krew-oxide-gated", "community_audit.py", "--git"),
    (BASE.parent / "experiments/krew-oxide-gated", "test_community.py", None),
    (BASE.parent / "experiments/krew-oxide-gated", "trace_audit.py", "--git"),
    (BASE.parent / "experiments/krew-oxide-gated", "test_trace.py", None),
    (BASE.parent / "experiments/krew-oxide-gated", "quality_audit.py", "--git"),
    (BASE.parent / "experiments/krew-oxide-gated", "test_quality.py", None),
    (LOWBIT, "rust_check.py", "--git", "--experts"),
    (LOWBIT, "rust_check.py", "--git", "--wide"),
    (LOWBIT, "rust_check.py", "--git", "--head-qkv"),
    (LOWBIT, "tests/test_checkpoint.py", None),
    (LOWBIT, "rust_check.py", "--git", "--gate-kv"),
    (LOWBIT, "rust_check.py", "--git", "--attn-proj"),
    (LOWBIT, "many_check.py", "--git", "--natural"),
    (LOWBIT, "many_chart.py", "--git"),
    (LOWBIT, "cyclic_check.py", "--git"),
    (LOWBIT, "expert_tiles_check.py", "--git", "--paired-experts"),
    (LOWBIT, "prefill_tiles_check.py", "--git"),
    (LOWBIT, "prefill_latency_check.py", "--git"),
    (LOWBIT, "device_jobs_check.py", "--git"),
    (LOWBIT, "vector_experts_check.py", "--git"),
    (LOWBIT, "attention_tiles_check.py", "--git", "--vectors"),
    (LOWBIT, "dash_check.py", "--git"),
    (LOWBIT, "suffix_limit.py", "--git"),
    (LOWBIT, "dash_check.py", "--git", "--wide"),
    (LOWBIT, "prefill_group_check.py", "--git"),
    (LOWBIT, "dash_check.py", "--git", "--series"),
    (LOWBIT, "refill_check.py", "--git"),
    (LOWBIT, "queue_progress.py", "--git"),
    (LOWBIT, "dash_check.py", "--git", "--double"),
    (LOWBIT, "dash_chart.py", None),
    (LOWBIT, "ring_check.py", "--git"),
    (LOWBIT, "refill_check.py", "--git", "--compact-tail"),
    (LOWBIT, "queue_progress.py", "--git", "--compact-tail"),
    (LOWBIT, "batch128_check.py", "--git"),
    (LOWBIT, "batch128_chart.py", None),
    (LOWBIT, "batch128_check.py", "--git", "--tiles", "128"),
    (LOWBIT, "tile_chart.py", None),
    (LOWBIT, "dash_check.py", "--git", "--quad"),
    (LOWBIT, "ring_pairs_check.py", "--git"),
    (LOWBIT, "ring_pairs_chart.py", None),
    (LOWBIT, "dash_check.py", "--git", "--tiles"),
    (LOWBIT, "preflight_check.py", "--git"),
    (LOWBIT, "batch128_check.py", "--git", "--chains"),
    (LOWBIT, "panel_check.py", "--git"),
    (LOWBIT, "batch128_check.py", "--git", "--screen"),
    (LOWBIT, "dash_check.py", "--git", "--panels"),
    (LOWBIT, "dash_check.py", "--git", "--octet"),
    (LOWBIT, "input_panel_check.py", "--git"),
    (LOWBIT, "batch128_check.py", "--git", "--attention"),
    (LOWBIT, "batch_comparison.py", None),
    (LOWBIT, "dash_check.py", "--git", "--attention"),
    (LOWBIT, "prefill_order_check.py", "--git"),
    (LOWBIT, "mixer_panel_check.py", "--git"),
    (LOWBIT, "batch128_check.py", "--git", "--mixer"),
    (LOWBIT, "dash_check.py", "--git", "--mixer"),
    (LOWBIT, "residual_check.py", "--git"),
    (LOWBIT, "residual_check.py", "--git", "--parity"),
    (LOWBIT, "parity_model_check.py", "--git"),
    (LOWBIT, "parity_holdout_check.py", "--git"),
    (LOWBIT, "h16_effects.py", None),
    (LOWBIT, "h16_check.py", "--git"),
    (LOWBIT, "h16_chart.py", None),
    (LOWBIT, "index_order_check.py", "--git"),
    (LOWBIT, "h16_shards_check.py", "--git"),
    (LOWBIT, "h16_polish_check.py", "--git"),
)


def run(git):
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "",
        "HF_HUB_OFFLINE": "1",
        "GIT_NO_LAZY_FETCH": "1",
        "GIT_TERMINAL_PROMPT": "0",
    }
    errors = []
    for root, name, history, *required in CHECKS:
        flags = [*required, *([history] if history and git else [])]
        label = " ".join([root.name + "/" + name, *flags])
        job = subprocess.run(
            [sys.executable, "-B", "-E", "-S", name, *flags],
            cwd=root,
            env=env,
            check=False,
            capture_output=True,
            text=True,
        )
        if job.returncode:
            print("FAIL", label, flush=True)
            print(job.stderr or job.stdout, file=sys.stderr)
            errors.append(label)
        else:
            print("PASS", label, flush=True)
    print(f"{len(CHECKS) - len(errors)}/{len(CHECKS)} checks passed")
    return int(bool(errors))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--git",
        action="store_true",
        help="Also verify source digests at the measured revisions using local Git history.",
    )
    sys.exit(run(cli.parse_args().git))
