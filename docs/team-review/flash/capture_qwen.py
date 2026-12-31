"""Capture the live inputs to all ten full-attention layers, preserving the SDPA result."""

import argparse
import json
import sys
from pathlib import Path
from unittest.mock import patch

import flash_plan as p
import flash_run as common
import torch
from safetensors.torch import save_file
from transformers import AutoTokenizer

REV = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
CASES = {"short": 49, "code": 847, "extended": 2177}
LAYER_IDS = tuple(range(3, 40, 4))
PINS = {
    "gb10-rmsnorm-gated/benchmark_model.py": "d4e84991242e4d3611e7bc803d0bb43b42d560915c8bf65a13970225117b7dea",
    "gb10-rmsnorm-gated/quality.py": "b269db0867b3fb3a03cb1f317f090b8799ef71c313e18552161d92cac4ba3be4",
    "gb10-rmsnorm-gated/torch-ext/gb10_rmsnorm_gated/op.py": "07fc8bc4bfc18d3e23a235568ea9809b0aaa222241c2470061852a37c3850512",
    "gb10-qwen4-attention/experiment.py": "feff8d2ce19eb05a4b89cac17cdbc8d5bc24734466f8421678601630c5640f7e",
    "gb10-qwen4-attention/torch-ext/gb10_qwen4_attention/sdpa.py": "f21f53e8787c03f772182258fc8395a8b730f044deb03c67141b8453dbd348ee",
    "gb10-qwen4-attention/torch-ext/gb10_qwen4_attention/checks.py": "2bc1d317fbd2d848112019f1f9f55515e5add2eef120d8d7f885b3fc2388dffb",
    "gb10-qwen4-attention/torch-ext/gb10_qwen4_attention/runtime.py": "d21d471ffdf0e32a96a6754e0157222bc157c3b17901bbad076754022e35cf7d",
}
STACK = {
    "models/qwen4_moe/modeling_qwen4_moe.py": "6e0bac4c340c90ece8ecfceb5e7ce461266c76c5ea762546377bbf83dee0d9ce",
    "masking_utils.py": "895d12a9c84700b7b1b9c85808630e412f3b4cd30421cd67d5c44d2dc591604a",
    "integrations/sdpa_attention.py": "3459958b5609c45a835ea44224d816281807b375a89f9d6e8dee693136fdd782",
}
BASE = "15f74493021604326976a8c17fa3c22d8fdb5ddd9156ed506a687e0959124d55"
require = p.require


def modules(root):
    import transformers

    src = Path(transformers.__file__).parent
    for name, sha in STACK.items():
        require(p.sha(src / name) == sha, "Transformers source mismatch")
    for name, sha in PINS.items():
        require(p.sha(root / "kernels" / name) == sha, "Qwen runner source mismatch")
    sys.path.insert(0, str(root / "kernels/gb10-qwen4-attention"))
    sys.path.insert(1, str(root / "kernels/gb10-rmsnorm-gated"))
    import benchmark_model
    import experiment
    import quality

    require(
        experiment.REVISION == REV and benchmark_model is quality.b,
        "Unexpected checkpoint",
    )
    path = root / "reports/qwen4-gb10/gb10-01/attention/standalone.json"
    require(p.sha(path) == BASE, "Different controls")
    return benchmark_model, quality, experiment, json.loads(path.read_bytes())["cases"]


def collect(q, k, v, y, mask, gb10, n, slot):
    pre = slot < 10
    width = n if pre else 1
    keys = n if pre else n + 1
    require(
        q.dtype == k.dtype == v.dtype == y.dtype == torch.bfloat16
        and mask.dtype == torch.bool,
        "Unexpected activation type",
    )
    require(
        q.shape == y.shape and k.shape == v.shape and mask.shape == (1, 1, width, keys),
        "Mask geometry",
    )
    require(
        all(torch.isfinite(t).all().item() for t in (q, k, v, y)), "Nonfinite values"
    )
    rec = {
        "phase": "prefill" if pre else "decode",
        "layer": LAYER_IDS[slot % 10],
        "mask": common.fingerprint(mask),
        "keys": keys,
        "rows": width,
    }
    if pre:
        require(q.shape == k.shape == (1, 16, n, 256), "Unexpected prefill SDPA")
        for t in (k, v):
            require(
                common.differences(t, t[:, ::8].repeat_interleave(8, dim=1)) == 0,
                "Cannot recover GQA",
            )
        k, v = k[:, ::8], v[:, ::8]
        triangular = torch.ones(n, n, device=mask.device, dtype=torch.bool).tril()
        count = int(torch.count_nonzero(mask[0, 0] != triangular).item())
        rec.update(different_mask=count, visible=int(mask.sum().item()))
        if count:
            return rec, None
    else:
        require(
            q.shape == (1, 2, 8, 256) and k.shape == (1, 2, n + 1, 256),
            "Unexpected packed SDPA",
        )
        original = q
        q, y = (t.reshape(1, 16, 1, 256) for t in (q, y))
        require(gb10.integration.sdpa.eligible(q, k, v, mask), "Unqualified decode")
        actual = gb10.decode_attention(q, k, v, mask)
        require(common.differences(actual, y) == 0, "GB10 matched route changed")
        visible = mask.flatten().nonzero().flatten()
        require(visible.numel() > 0, "Empty keys")
        k, v = (t.index_select(2, visible) for t in (k, v))
        compact = torch.nn.functional.scaled_dot_product_attention(
            original, k, v, torch.ones_like(mask[..., : visible.numel()]), scale=1 / 16
        )
        rec.update(
            visible=visible.numel(),
            indices=common.fingerprint(visible),
            gb10=common.fingerprint(actual.transpose(1, 2)),
            compact=common.fingerprint(compact),
            compact_changes=common.differences(compact, y.reshape_as(compact)),
        )
    batch = {
        name: t.transpose(1, 2).contiguous().cpu().clone()
        for name, t in zip(("q", "k", "v", "y"), (q, k, v, y), strict=True)
    }
    rec["tensors"] = {k: common.fingerprint(v) for k, v in batch.items()}
    return rec, batch


def infer(model, x, quality):
    cfg = quality.greedy(model, 2)
    cfg.min_new_tokens = 2
    cfg.output_logits = True
    cfg.return_dict_in_generate = True
    out = model.generate(**x, generation_config=cfg)
    logits = torch.cat(out.logits)
    require(
        logits.shape == (2, 248320) and logits.dtype == torch.float32,
        "Generation signature",
    )
    return {"ids": out.sequences[0, -2:].tolist(), "logits": common.fingerprint(logits)}


def sample(inputs, model, quality, kernel, path):
    # Capture the unmodified SDPA call. All candidates run only after generation.
    reference = infer(model, inputs, quality)
    saved = []
    original = torch.nn.functional.scaled_dot_product_attention

    def observe(q, k, v, **kw):
        y = original(q, k, v, **kw)
        if q.ndim == 4 and q.shape[-1] == 256:
            require(
                kw["scale"] == 1 / 16
                and not kw["dropout_p"]
                and not kw["is_causal"]
                and not kw.get("enable_gqa"),
                "Unexpected options",
            )
            saved.append(
                tuple(t.detach().clone() for t in (q, k, v, y, kw["attn_mask"]))
            )
        return y

    with patch.object(torch.nn.functional, "scaled_dot_product_attention", observe):
        observed = infer(model, inputs, quality)
    require(
        observed == reference and len(saved) == 20, "Instrumentation changed generation"
    )
    n = inputs["input_ids"].shape[-1]
    records = []
    for i, pack in enumerate(saved):
        rec, batch = collect(*pack, kernel, n, i)
        if batch is not None:
            save_file(batch, path / f"{i}.safetensors")
        records.append(rec)
    return {
        "input": common.fingerprint(inputs["input_ids"]),
        "n": n,
        "control": reference,
        "observed": observed,
        "layers": records,
    }


@torch.inference_mode()
def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "checkpoint", "folder"):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    require(
        args.checkpoint.name == REV and torch.cuda.get_device_capability() == (12, 1),
        "Checkpoint or device",
    )
    require(not (args.folder / "capture.json").exists(), "Use empty folder")
    b, quality, experiment, base = modules(args.root.resolve())
    b.ROOT.joinpath(".local").mkdir(exist_ok=True)
    torch.manual_seed(42)
    torch.set_num_threads(4)
    kernel = experiment.kernel()
    meta = {
        "model": REV,
        "kernel": experiment.check_build(experiment.ROOT),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(),
        "sources": PINS,
        "stack": STACK,
        "base": BASE,
        "script": p.sha(Path(__file__)),
        "cases": {},
    }
    tokenizer = AutoTokenizer.from_pretrained(
        args.checkpoint / "tokenizer-compat", local_files_only=True
    )
    model = b.load_model(args.checkpoint)
    require(len(model.model.language_model.layers) == 40, "Decoder length")
    require(
        tuple(
            i
            for i, t in enumerate(model.model.language_model.layers)
            if hasattr(t, "self_attn")
        )
        == LAYER_IDS,
        "Layer order",
    )
    for name, n in CASES.items():
        x = quality.encode(tokenizer, b.PROMPTS[name if name != "extended" else "code"])
        if name == "extended":
            x = {k: v.repeat(1, 3)[:, :n].contiguous() for k, v in x.items()}
        folder = args.folder / name
        folder.mkdir()
        require(x["input_ids"].shape == (1, n), "Unexpected tokens")
        result = sample(x, model, quality, kernel, folder)
        if name in base:
            require(
                result["control"]["ids"] == base[name]["audit"]["baseline"]["ids"][:2],
                "Changed control tokens",
            )
        meta["cases"][name] = result
        print(name, n, sum("tensors" in d for d in result["layers"]), flush=True)
    meta["verified"] = p.digest(meta)
    common.save(args.folder / "capture.json", meta)


if __name__ == "__main__":
    main()
