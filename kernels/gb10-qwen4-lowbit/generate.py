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


def encode(tok, text):
    ids = tok.apply_chat_template(
        [{"role": "user", "content": text}],
        enable_thinking=False,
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
    args = parser.parse_intermixed_args()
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
    inputs = [encode(tok, prompt) for prompt in prompts]
    for ids in inputs:
        if ids.size(1) + args.max_new_tokens - 1 > 2048:
            parser.error(
                f"Prompt has {ids.size(1)} tokens. Need input + output - 1 <= 2048."
            )
    api = package("gb10-qwen4-lowbit")
    attn = package("gb10-qwen4-attention")
    rms = package("gb10-rmsnorm-gated")
    model = api.interleave_(prepare(api, args))
    with (
        torch.inference_mode(),
        api.decoder(model, attn, rms=rms, router=True) as runner,
    ):
        for ids in inputs:
            torch.cuda.synchronize()
            start = perf_counter()
            output, _ = runner.generate(ids, args.max_new_tokens)
            torch.cuda.synchronize()
            elapsed = perf_counter() - start
            text = tok.decode(output, skip_special_tokens=True)
            if args.jsonl:
                row = {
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
