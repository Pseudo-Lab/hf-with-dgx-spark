"""Score GGUF weights on the same token stream and BF16 KL slices as study.py."""

import argparse
import ctypes as ct
import hashlib
from contextlib import contextmanager
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file
from transformers import AutoTokenizer

import accuracy
import community
import record

VOCAB = 248320


@contextmanager
def evaluator(library, model):
    lib = ct.CDLL(str(library.resolve()))
    lib.krew_create.argtypes = [ct.c_char_p]
    lib.krew_create.restype = ct.c_void_p
    lib.krew_logits.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int]
    lib.krew_logits.restype = ct.c_void_p
    lib.krew_release.argtypes = [ct.c_void_p]
    lib.krew_release.restype = None
    handle = lib.krew_create(bytes(model))
    if not handle:
        raise RuntimeError("Failed to load GGUF")

    def scores(ids):
        if not (
            ids.dtype == torch.int64
            and ids.device.type == "cpu"
            and ids.is_contiguous()
            and ids.ndim == 1
        ):
            raise ValueError("Expected a flat CPU token block")
        n = ids.numel()
        addr = lib.krew_logits(handle, ids.data_ptr(), n)
        if not addr:
            raise RuntimeError("Incomplete GGUF logits")
        buf = (ct.c_float * (n * VOCAB)).from_address(addr)
        # Synchronous copy. No alias outlives the C++ buffer's validity.
        return torch.frombuffer(buf, dtype=torch.float32).reshape(n, VOCAB)[:-1].cuda()

    try:
        yield scores
    finally:
        lib.krew_release(handle)


@torch.inference_mode()
def evaluate(get_scores, stream, private, limit):
    rows = []
    for i, ids in enumerate(torch.tensor(stream, dtype=torch.long).split(2048)):
        if limit is not None and i >= limit:
            break
        path = private / f"block-{i:04d}.safetensors"
        with safe_open(path, framework="pt") as f:
            if f.metadata()["ids"] != accuracy.checksum(ids):
                raise ValueError("Changed WikiText-2 inputs")
        ref = load_file(str(path), device="cuda:0")
        x = get_scores(ids)
        labels = ids[1:].cuda()
        loss, top = accuracy.metric_row(x, labels)
        row = {
            "block": i,
            "targets": ids.numel() - 1,
            "nll_sum": loss.item(),
            "correct": (top == labels).sum().item(),
            "agree": (top == ref["top"]).sum().item(),
            "logits_sha256": None,
        }
        if i % 16 == 0:
            kl, peak = accuracy.divergence(ref["scores"], x[:128])
            row.update(
                kl_positions=128,
                kl_sum=kl,
                kl_max=peak,
                logits_sha256=accuracy.checksum(x[:128]),
            )
            print(
                "wiki",
                i,
                "mean loss",
                row["nll_sum"] / row["targets"],
                "mean KL",
                kl / 128,
                flush=True,
            )
        rows.append(row)
        del x, ref
    return {
        "dataset": accuracy.WIKI_DATA,
        "file": accuracy.WIKI_FILE,
        "revision": accuracy.WIKI_REV,
        "split_sha256": accuracy.WIKI_SHA,
        "ids_sha256": accuracy.digest(stream),
        "total_tokens": len(stream),
        "block_size": 2048,
        "blocks": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("server", "library", "model", "root", "wiki", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--blocks", type=int)
    args = parser.parse_args()
    args.draft = None
    record.setup()
    provenance = community.identity(args)
    files = [
        Path(__file__),
        Path(__file__).with_name("teacher.cpp"),
        Path(accuracy.__file__),
        Path(record.__file__),
    ]
    info = record.environment(files)
    info.update(
        provenance=provenance,
        llama_cpp=community.CPP,
        model_file=args.model.name,
        library_sha256=hashlib.sha256(args.library.read_bytes()).hexdigest(),
        dtype="torch.float32",
    )
    tok = AutoTokenizer.from_pretrained(
        args.root / "tokenizer-compat", local_files_only=True
    )
    with evaluator(args.library, args.model) as api:
        info["wiki"] = evaluate(api, accuracy.corpus(tok), args.wiki, args.blocks)
    print(accuracy.distribution(info["wiki"]["blocks"]), flush=True)
    record.save(args.out, info)


if __name__ == "__main__":
    main()
