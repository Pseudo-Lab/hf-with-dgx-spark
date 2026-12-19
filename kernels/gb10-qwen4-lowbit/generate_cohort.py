"""Run one greedy batch of four or eight chats with the Qwen4 MTP layer."""

import argparse
import json
import sys
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter

import gb10_memory

EOS = (248044, 248046)


def options(prompts, capacity, count, depth):
    n = len(prompts)
    if n not in (4, 8) or any(not isinstance(p, str) or not p.strip() for p in prompts):
        raise ValueError("Supply exactly four or eight nonempty prompts")
    valid = (1, 2, 3, 7) if n == 4 else (1, 3)
    depth = (3 if n == 4 else 1) if depth is None else depth
    if type(depth) is not int or depth not in valid:
        raise ValueError(f"Use one of {valid} for {n} prompts")
    if (
        type(capacity) is not int
        or capacity not in (2048, 4096)
        or type(count) is not int
        or count < 1
    ):
        raise ValueError(
            "Use a 2048- or 4096-position cache and a positive output limit"
        )
    room = capacity - count + 1 - (depth if count > 1 else 0)
    if room < 1:
        raise ValueError("No room for an input and the final verification block")
    return depth, room


def inputs(args, source):
    if args.prompts:
        prompts = args.prompts
    else:
        prompts = json.load(source)
    if not isinstance(prompts, list) or not prompts:
        raise ValueError("Standard input must be a JSON array of strings")
    depth, room = options(prompts, args.capacity, args.max_new_tokens, args.depth)
    if args.staged_prefill and args.w3_cache is None:
        raise ValueError("--staged-prefill requires --w3-cache")
    if args.window_limit and depth not in (3, 7):
        raise ValueError("--window-limit requires MTP3 or MTP7")
    if args.bf16_tiles and (
        args.w3_cache is not None or len(prompts) * (depth + 1) != 32
    ):
        raise ValueError(
            "--bf16-tiles needs four BF16 MTP7 or eight BF16 MTP3 requests"
        )
    return prompts, depth, room


def generate(args, prompts, depth, room):
    import torch
    from transformers import AutoTokenizer

    from generate import encode, package

    torch.set_num_threads(4)
    torch.manual_seed(741)
    tok = AutoTokenizer.from_pretrained(
        args.root / "tokenizer-compat", local_files_only=True
    )
    if args.reserve_gib is not None:
        cap = gb10_memory.apply(torch.cuda, args.reserve_gib)
        print("CUDA allocator", json.dumps(cap, sort_keys=True), file=sys.stderr)
    ids = [encode(tok, p, args.thinking) for p in prompts]
    for i, x in enumerate(ids):
        if x.size(1) > room:
            raise ValueError(
                f"Prompt {i} uses {x.size(1)} positions, maximum {room} including the chat template"
            )
    low = package("gb10-qwen4-lowbit")
    att = package("gb10-qwen4-attention")
    rms = package("gb10-rmsnorm-gated")
    binary = package("gb10-binary-draft")
    w3 = args.w3_cache is not None
    if w3:
        print("Lossy W3 target. Outputs may differ from BF16.", file=sys.stderr)
        model = low.load_cache(args.root, args.w3_cache)
        low.prepare_(model, rust_w3=True)
    else:
        model = low.load_lossless(
            args.root, dense="extended", rust_pack=True, mapped_grams=True
        )
        low.prepare_(model, rust_vector_experts=True, rust_vector_attn=True)
    proposal = low.load_mtp(
        args.root,
        depth=depth,
        adaptive=depth == 7,
        binary=binary,
        projection_bits=(8, 4),
    )
    with (
        torch.inference_mode(),
        low.decoder(
            model,
            att,
            rms=rms,
            router=True,
            accelerated=True,
            capacity=args.capacity,
            draft=proposal,
            retain_prefill=True,
            rust_ple=True,
            rust_delta=True,
            rust_gate_kv=True,
            rust_int8=w3,
            screen_head=not w3,
            screen_bits=5 if w3 else 4,
        ) as runner,
        runner.staged_prefill() if args.staged_prefill else nullcontext(),
    ):
        worker = runner.concurrent_mtp(
            len(ids),
            shared_qo=args.projections != "separate",
            shared_routes=args.projections == "routes",
            fixed=args.fixed,
            bf16_tiles=args.bf16_tiles,
            window_limit=args.window_limit,
        )
        torch.cuda.synchronize()
        start = perf_counter()
        outputs, _ = worker.generate_queue(ids, args.max_new_tokens)
        torch.cuda.synchronize()
        seconds = perf_counter() - start
        summary = {
            "target": "w3" if w3 else "bf16",
            "depth": depth,
            "window_limit": args.window_limit,
            "requests": len(ids),
            "projections": args.projections,
            "fixed": args.fixed,
            "staged_prefill": args.staged_prefill,
            "verifications": len(worker.commits),
            "output_tokens": sum(map(len, outputs)),
            "generation_seconds": seconds,
            "aggregate_tps": sum(map(len, outputs)) / seconds,
        }
        print(json.dumps(summary, sort_keys=True), file=sys.stderr)
        for i, (prompt, seq) in enumerate(zip(ids, outputs, strict=True)):
            row = {
                "index": i,
                "prompt_tokens": prompt.numel(),
                "tokens": len(seq),
                "finish": "stop" if seq[-1] in EOS else "length",
                "text": tok.decode(seq, skip_special_tokens=True),
            }
            if args.include_ids:
                row["ids"] = seq
            print(json.dumps(row, ensure_ascii=False))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, help="Local Qwen4-35B-A3B checkpoint")
    p.add_argument(
        "prompts",
        nargs="*",
        help="Four or eight strings. If absent read one JSON array on stdin.",
    )
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--capacity", type=int, choices=(2048, 4096), default=2048)
    p.add_argument(
        "--depth",
        type=int,
        help="Four prompts support 1,2,3,7 (default 3), eight support 1,3 (default 1)",
    )
    p.add_argument(
        "--w3-cache",
        type=Path,
        help="Use a local lossy cyclic W3 cache with INT8 attention",
    )
    p.add_argument(
        "--projections",
        choices=("separate", "qo", "routes"),
        default="separate",
        help="Share draft Q/O, or Q/O plus expert launches",
    )
    p.add_argument(
        "--reserve-gib",
        type=int,
        help="Lower the native allocator limit at startup on GB10",
    )
    p.add_argument(
        "--staged-prefill",
        action="store_true",
        help="Use shared W3 prompt tiles with 50 MiB of additional column factors",
    )
    p.add_argument(
        "--window-limit",
        type=int,
        choices=(0, 8, 12, 16),
        default=0,
        help="Retain this many accepted FP32 updates before a block crosses the boundary",
    )
    p.add_argument(
        "--bf16-tiles",
        action="store_true",
        help="Share vectorized BF16 panels across four MTP7 or eight MTP3 requests",
    )
    p.add_argument("--thinking", action="store_true")
    p.add_argument(
        "--fixed",
        action="store_true",
        help="Suppress EOS for fixed-length throughput tests",
    )
    p.add_argument("--include-ids", action="store_true")
    a = p.parse_intermixed_args()
    try:
        prompts, depth, room = inputs(a, sys.stdin)
        generate(a, prompts, depth, room)
    except ValueError as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
