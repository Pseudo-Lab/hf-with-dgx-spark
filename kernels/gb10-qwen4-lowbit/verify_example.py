"""Check the card and chat examples locally on the pinned GB10 environment.

Use a fresh process for each model. No model code is downloaded by this
script. Only the requested original-control run loads Transformers weights
separately. The normal decoder never calls this program.
"""

import argparse
import hashlib
import json
from pathlib import Path

CARD_INPUT = (1, 2, 3)
LIMIT = 32
EXPECTED = (
    "82713e33d1c3665ea5f672b07159c3547fb83ce6a86b8fef126f7fe8852c8b94",
    "b3d1c6959605ea8e570bb5979d1275442a309eb0634843b55af82787c276200e",
)
CHATS = (
    "b2471714512908aed05727b27540fc10ea4acfe93079013064aa2f7789cdba3b",
    "74984766b145b5087b0cb8f6674542eebeeaba31105345aa7105b9dcc85e5999",
)


def digest(values):
    data = json.dumps(values, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check_chat(path, *, rust_attn_proj=False):
    with path.open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    require(len(rows) == len(CHATS), "Expected the two README prompts in order")
    for i, (row, expected) in enumerate(zip(rows, CHATS, strict=True)):
        for field in ("ttft_seconds", "decode_tok_s", "total_seconds"):
            row.pop(field, None)
        if rust_attn_proj:
            require(
                row.pop("rust_attn_proj", None) is True,
                f"Missing Rust attention projections on request {i + 1}",
            )
        require(digest(row) == expected, f"Unexpected CLI output on request {i + 1}")
    print("Both chat outputs and proposal counts match")


def native(root):
    import torch
    from transformers import BatchEncoding

    import record

    record.setup()
    source = BatchEncoding(
        {"input_ids": torch.tensor([CARD_INPUT], device="cuda", dtype=torch.long)}
    )
    model = record.b.load_model(root)
    with torch.inference_mode():
        ids, raw = record.native(model, source, LIMIT)
        return ids, raw.cpu()


def candidate(root, packages):
    from kernels import get_local_kernel

    def local(name):
        return get_local_kernel((packages / name / "build").resolve())

    return run_with(root, local)


def run_with(root, local):
    """Use the same decoder with a local build or an offline snapshot."""
    import torch

    low = local("gb10-qwen4-lowbit")
    attn = local("gb10-qwen4-attention")
    rms = local("gb10-rmsnorm-gated")
    binary = local("gb10-binary-draft")
    model = low.load_lossless(root, dense="extended")
    low.prepare_(model, rust_experts=True, rust_qkv=True)
    draft = low.load_mtp(
        root, depth=7, adaptive=True, binary=binary, projection_bits=(8, 4)
    )
    with (
        torch.inference_mode(),
        low.decoder(
            model,
            attn,
            rms=rms,
            router=True,
            accelerated=True,
            draft=draft,
            screen_head=True,
            screen_bits=4,
            retain_prefill=True,
            rust_gate_kv=True,
        ) as runner,
    ):
        prompt = torch.tensor([CARD_INPUT], device="cuda", dtype=torch.long)
        ids, _ = runner.generate(prompt, LIMIT)
        projected = runner.head.projected
        require(projected > 0, "W4 screening did not run")
        trace, scores = runner.generate(prompt, LIMIT, output_logits=True)
        require(trace == ids, "Full scores and screened IDs diverged")
        require(runner.head.projected == projected, "Screened a full-logit request")
        return ids, torch.cat(scores).view(len(ids), -1).float().cpu()


def fingerprints(ids, scores):
    import torch

    require(0 < len(ids) <= LIMIT, "Bad generated length")
    require(
        scores.shape == (len(ids), 248320) and scores.dtype == torch.float32,
        "Expected full FP32 scores",
    )
    raw = scores.detach().contiguous().view(torch.uint8).numpy()
    return digest(ids), hashlib.sha256(raw).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "path", type=Path, help="Local checkpoint directory, or JSONL file with --chat"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--reference", action="store_true", help="Run only unmodified Transformers"
    )
    mode.add_argument(
        "--chat", action="store_true", help="Verify both --rust-mtp7 CLI outputs on CPU"
    )
    parser.add_argument(
        "--rust-attn-proj",
        action="store_true",
        help="With --chat require the optional attention projection kernels",
    )
    args = parser.parse_args()
    if args.rust_attn_proj and not args.chat:
        parser.error("--rust-attn-proj requires --chat")
    if args.chat:
        return check_chat(args.path, rust_attn_proj=args.rust_attn_proj)
    require(args.path.is_dir(), "Expected the local checkpoint directory")
    package_root = Path(__file__).resolve().parents[1]
    ids, scores = (
        native(args.path) if args.reference else candidate(args.path, package_root)
    )
    observed = fingerprints(ids, scores)
    require(observed == EXPECTED, f"Unexpected ID or raw logit digest: {observed}")
    print(f"{len(ids)} token IDs and {scores.numel()} raw FP32 scores match")


if __name__ == "__main__":
    main()
