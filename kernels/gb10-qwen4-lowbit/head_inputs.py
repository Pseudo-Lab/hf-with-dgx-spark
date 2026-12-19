"""Save private, unpadded Qwen 4 head inputs from a native reference run."""

import argparse
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import AutoTokenizer

import evidence as ev
import record as r
import study


@torch.inference_mode()
def capture(root, reference, output):
    if output.exists() or output.suffix != ".safetensors":
        raise ValueError("Choose a new, private .safetensors file")
    if reference["profile"] != "reference" or reference["revision"] != ev.REVISION:
        raise ValueError("Expected the original Qwen4-35B-A3B checkpoint")
    r.setup()
    tok = AutoTokenizer.from_pretrained(
        root / "tokenizer-compat", local_files_only=True
    )
    model = r.b.load_model(root)
    rows = []

    def observe(op, inputs):
        h = inputs[0]
        if h.dtype != torch.bfloat16 or h.shape != (1, 1, 2048):
            raise ValueError("Unexpected reference output projection")
        rows.append(h.detach().clone())

    handle = model.lm_head.register_forward_pre_hook(observe)
    try:
        fresh = r.native_stamp(model, tok)
        study.equal(fresh, reference["traces"], "reference before head comparison")
    finally:
        handle.remove()
    if len(rows) != 256 or list(fresh) != ["short", "code"]:
        raise ValueError("Missing greedy projections")
    output.parent.mkdir(exist_ok=True, parents=True)
    save_file(
        {"inputs": torch.cat(rows).view(256, 2048).cpu()},
        str(output),
        metadata={"reference": ev.fingerprint(fresh)},
    )
    print(
        "Verified 256 reference positions, both caches and original logits.", flush=True
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--records", type=Path, default=ev.OUT)
    args = p.parse_args()
    capture(args.root, ev.read(args.records / "reference.json"), args.output)
