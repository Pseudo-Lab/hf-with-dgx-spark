"""Run batches of four or eight greedy chats with the Qwen4 MTP layer."""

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
    return validate(args, prompts)


def validate(args, prompts):
    if not isinstance(prompts, list) or not prompts:
        raise ValueError("Standard input must be a JSON array of strings")
    join = getattr(args, "join_prefill", None)
    ragged = getattr(args, "pack_chunks", False)
    if type(ragged) is not bool or (ragged and join is None):
        raise ValueError("--pack-chunks requires --join-prefill")
    if join is not None and (
        type(join) is not int
        or join not in (4, 8)
        or args.capacity != 2048
        or len(prompts) != 8
        or (args.depth is not None and (type(args.depth) is not int or args.depth != 3))
    ):
        raise ValueError(
            "--join-prefill requires eight requests, --depth 3 and --capacity 2048"
        )
    depth, room = options(
        prompts, args.capacity, args.max_new_tokens, 3 if join else args.depth
    )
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


def batches(args, source):
    """Read just one batch ahead of loading, then wait for each response."""
    if not args.jsonl:
        yield inputs(args, source)
        return
    if args.prompts:
        raise ValueError("--jsonl reads standard input only")
    width = None
    for number, line in enumerate(source, 1):
        try:
            incoming = validate(args, json.loads(line))
            n = len(incoming[0])
            if width is None:
                width = n
            if n != width:
                raise ValueError(f"Expected {width} requests in every batch")
        except ValueError as exc:
            raise ValueError(f"JSONL line {number}: {exc}") from exc
        yield incoming
    if width is None:
        raise ValueError("--jsonl expects at least one array")


def tokenize(prompts, tok, encode, args, room):
    ids = [encode(tok, p, args.thinking) for p in prompts]
    for i, x in enumerate(ids):
        if x.size(1) > room:
            raise ValueError(
                f"Prompt {i} uses {x.size(1)} positions, maximum {room} including the chat template"
            )
    return ids


def install(worker, width, *, w3, ragged=False):
    if width is not None:
        mode = "ragged" if ragged else "chunk"
        worker.set_prefill_group(width, projections=mode if w3 else "bf16-" + mode)


def respond(args, worker, depth, ids, tok, *, synchronize, batch, setup):
    w3 = args.w3_cache is not None
    synchronize()
    start = perf_counter()
    outputs, _ = worker.generate_queue(ids, args.max_new_tokens)
    synchronize()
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
    if getattr(args, "pack_chunks", False):
        summary["pack_chunks"] = True
    if args.join_prefill:
        summary.update(
            join_prefill=args.join_prefill,
            join_eligible=all(33 <= x.size(1) <= 128 for x in ids),
        )
    if args.jsonl:
        summary["batch"] = batch
    if setup is not None and (args.jsonl or args.join_prefill):
        summary["setup_seconds"] = setup
    print(json.dumps(summary, sort_keys=True), file=sys.stderr, flush=True)
    for i, (prompt, seq) in enumerate(zip(ids, outputs, strict=True)):
        row = {
            "index": i,
            "prompt_tokens": prompt.numel(),
            "tokens": len(seq),
            "finish": "stop" if seq[-1] in EOS else "length",
            "text": tok.decode(seq, skip_special_tokens=True),
        }
        if args.jsonl:
            row["batch"] = batch
        if args.include_ids:
            row["ids"] = seq
        print(json.dumps(row, ensure_ascii=False))
    sys.stdout.flush()


def generate(args, prompts, depth, room, *, more=()):
    started = perf_counter()
    import torch
    from generate import encode, package
    from transformers import AutoTokenizer

    torch.set_num_threads(4)
    torch.manual_seed(741)
    tok = AutoTokenizer.from_pretrained(
        args.root / "tokenizer-compat", local_files_only=True
    )
    if args.reserve_gib is not None:
        cap = gb10_memory.apply(torch.cuda, args.reserve_gib)
        print("CUDA allocator", json.dumps(cap, sort_keys=True), file=sys.stderr)
    ids = tokenize(prompts, tok, encode, args, room)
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
            screen_head=not w3 and not args.join_prefill,
            screen_bits=5 if w3 or args.join_prefill else 4,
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
        install(worker, args.join_prefill, w3=w3, ragged=args.pack_chunks)
        torch.cuda.synchronize()
        setup = perf_counter() - started
        respond(
            args,
            worker,
            depth,
            ids,
            tok,
            synchronize=torch.cuda.synchronize,
            batch=0,
            setup=setup,
        )
        del ids
        for i, (incoming, _, _) in enumerate(more, 1):
            ids = tokenize(incoming, tok, encode, args, room)
            respond(
                args,
                worker,
                depth,
                ids,
                tok,
                synchronize=torch.cuda.synchronize,
                batch=i,
                setup=None,
            )
            del ids


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, help="Local Qwen4-35B-A3B checkpoint")
    p.add_argument(
        "prompts",
        nargs="*",
        help="Four or eight strings. If absent read one JSON array on stdin.",
    )
    p.add_argument(
        "--jsonl",
        action="store_true",
        help="Read one same-size JSON array per line on stdin, reusing one worker",
    )
    p.add_argument(
        "--pack-chunks",
        action="store_true",
        help="With --join-prefill, also share DeltaNet work between 33..64 and 65..128 token inputs in the same group.",
    )
    p.add_argument(
        "--join-prefill",
        type=int,
        choices=(4, 8),
        help="Share input projections and compatible DeltaNet chunks in groups of 4 or 8. Requires eight chats and capacity 2048. Selects MTP3 with full logits. Outside 33..128 input tokens use ordinary prompt groups.",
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
        stream = batches(a, sys.stdin)
        generate(a, *next(stream), more=stream)
    except ValueError as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
