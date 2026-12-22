"""Check the local decision inputs without running the model or requiring a GPU."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from accelerate import init_empty_weights
from analyze import IDS, SIZES
from calls import bits, require
from checkpoint import MANIFEST, verify
from measure import adapter_layout, random_ids
from peft import PeftModel
from probes import CASES, format_prompt
from safetensors.torch import load_file
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model", type=Path)
    folder = cli.parse_args().model
    expected = json.loads(MANIFEST.with_name("signals.json").read_bytes())
    files = json.loads(MANIFEST.read_bytes())["files"]
    subset = {k: e for k, e in files.items() if e["size"] < 256 * 2**20}
    verify(folder, subset)
    head = load_file(str(folder / "head.safetensors"), device="cpu")
    require(
        all(
            t.dtype == torch.float32 and torch.isfinite(t).all() for t in head.values()
        ),
        "Bad head weights",
    )
    require(
        head["proj.weight"].shape == (24, 4096) and head["proj.bias"].shape == (24,),
        "Head shape",
    )
    config = json.loads((folder / "config.json").read_bytes())
    cfg = SimpleNamespace(**config)
    require(
        cfg.vocab_size == 248320 and cfg.num_hidden_layers == 32, "Incorrect vocabulary"
    )
    cfg0 = AutoConfig.from_pretrained(folder, local_files_only=True)
    with init_empty_weights():
        model = AutoModelForCausalLM.from_config(cfg0, dtype=torch.bfloat16)
    require(
        sum(t.numel() for t in model.parameters()) == 8953803264,
        "Unexpected model dimensions",
    )
    attached = PeftModel.from_pretrained(
        model, str(folder / "adapter"), local_files_only=True, low_cpu_mem_usage=True
    )
    adapter = load_file(str(folder / "adapter" / "adapter_model.safetensors"))
    count = adapter_layout(attached, adapter, compare=False)
    print("verified", count, "adapter tensor shapes without backbone weights")
    tok = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    data = []
    for k, s, q, v, y in CASES:
        ids = tok(
            format_prompt(k, s, q, v), return_tensors="pt", add_special_tokens=False
        ).input_ids
        require(0 <= y < len(v), "Invalid target")
        data.append({"kind": k, "input": bits(ids), "length": ids.numel()})
    host = SimpleNamespace(
        device="cpu", config=SimpleNamespace(get_text_config=lambda: cfg)
    )
    for length in SIZES:
        require(
            bits(random_ids(host, length)) == IDS[length], "Different random integers"
        )
    more = random_ids(host, 512, 16)
    require(
        torch.equal(more[:, :512], random_ids(host, 512))
        and torch.equal(more[:, :516], random_ids(host, 512, 4)),
        "Changed prefix",
    )
    require(
        expected == {"prompts": data, "suffix": bits(more[:, 512:])},
        "Different decision IDs",
    )
    require(not torch.cuda.is_initialized(), "Expected CPU-only preflight")
    print("verified", len(data), "decision inputs and", len(IDS), "timing inputs")


if __name__ == "__main__":
    main()
