"""Greedy text generation from a pinned local Qwen4 checkpoint."""

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import kernels
import torch
from transformers import AutoTokenizer

from plans import MIXED, UNIFORM, layout

HERE = Path(__file__).resolve().parent
DEFAULT_RECORDS = HERE.parents[1] / "reports/qwen4-gb10/gb10-01/lowbit"


def package(name):
    return kernels.get_local_kernel(HERE.parent / name / "build")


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


def prepare(api, a):
    if a.cached:
        return api.load_cache(a.root, a.cached)
    if a.profile == "lossless-plus":
        return api.load_lossless(a.root, dense="extended")
    options, _ = layout(a.profile, a.records)
    model = api.load_quantized(a.root, **options)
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


def options(api, model, args):
    capable = getattr(model, "_gb10_dense", None) in ("extended", *api.dense.INT8_MODES)
    accelerated = capable if args.engine == "auto" else args.engine == "stream"
    if accelerated and not capable:
        raise ValueError("The stream engine requires all 273 projections to be packed")
    if not accelerated and (args.mtp or args.dflash):
        raise ValueError("Drafts require the stream engine and 273 packed projections")
    if accelerated:
        api.prepare_(model)
    else:
        api.interleave_(model)
    draft = None
    if args.mtp:
        draft = api.load_mtp(args.root, depth=args.mtp)
    elif args.dflash:
        draft = api.load_dflash(
            args.root, args.dflash, depth=args.dflash_depth or 7, adaptive=args.adaptive
        )
    return {"accelerated": accelerated, "draft": draft}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Local Qwen4-35B-A3B snapshot")
    parser.add_argument(
        "prompts",
        nargs="*",
        help="Zero or more prompts. Default reads one prompt from stdin.",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--profile", choices=["lossless-plus", *MIXED, *UNIFORM])
    group.add_argument(
        "--cached", type=Path, help="Load a trusted private cache of a lossy model"
    )
    parser.add_argument(
        "--save-cache", type=Path, help="Save a new, private cache before interleaving"
    )
    parser.add_argument("--records", type=Path, default=DEFAULT_RECORDS)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--jsonl", action="store_true")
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
    args = parser.parse_intermixed_args()
    if args.adaptive and (args.dflash is None or args.dflash_depth not in (None, 7)):
        parser.error("Use --adaptive only with --dflash and depth 7")
    if args.dflash_depth is not None and args.dflash is None:
        parser.error("--dflash-depth requires --dflash DIR")
    if args.engine == "classic" and (args.mtp or args.dflash):
        parser.error("Use --engine stream or auto for proposals")
    if args.profile is None and args.cached is None:
        args.profile = "lossless-plus"
    if args.save_cache and (args.profile == "lossless-plus" or args.cached):
        parser.error("--save-cache requires a fresh low-bit conversion")
    if args.save_cache and (
        args.save_cache.exists() or args.save_cache.suffix != ".safetensors"
    ):
        parser.error("--save-cache needs an unused .safetensors path")
    if not 1 <= args.max_new_tokens <= 2048:
        parser.error("Use 1..2048 output tokens")
    prompts = args.prompts or [sys.stdin.read()]
    if any(not p.strip() for p in prompts):
        parser.error("Provide at least one nonempty prompt")
    if args.profile != "lossless-plus":
        print(
            "Lossy weights. Answers can differ from the original BF16 model.",
            file=sys.stderr,
        )
    torch.set_num_threads(4)
    torch.manual_seed(741)
    tok = AutoTokenizer.from_pretrained(
        args.root / "tokenizer-compat", local_files_only=True
    )
    inputs = [encode(tok, prompt, args.thinking) for prompt in prompts]
    for ids in inputs:
        if ids.size(1) + args.max_new_tokens - 1 > 2048:
            parser.error(
                f"Prompt has {ids.size(1)} tokens. Need input + output - 1 <= 2048."
            )
    api = package("gb10-qwen4-lowbit")
    attn = package("gb10-qwen4-attention")
    rms = package("gb10-rmsnorm-gated")
    model = prepare(api, args)
    configuration = options(api, model, args)
    draft = configuration["draft"]
    with (
        torch.inference_mode(),
        api.decoder(model, attn, rms=rms, router=True, **configuration) as runner,
    ):
        for ids in inputs:
            timer = Timer() if args.jsonl else None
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
                    "draft": draft.kind if draft else None,
                    "proposals": draft.depth * len(accepted) if draft else 0,
                    "matches": sum(accepted),
                    "verified_proposals": sum(getattr(runner, "checked", ())),
                    "adaptive": args.adaptive,
                    "verification_blocks": len(accepted),
                    "ttft_seconds": timer.times[1] - start,
                    "decode_tok_s": rate,
                    "profile": args.profile or "user-cache",
                    "prompt_tokens": ids.size(1),
                    "generated_ids": output,
                    "eos": output[-1] in (248044, 248046),
                    "total_seconds": elapsed,
                    "text": text,
                }
                print(json.dumps(row, ensure_ascii=False), flush=True)
            else:
                print(text, flush=True)


if __name__ == "__main__":
    main()
