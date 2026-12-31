"""Exercise the first Qwen4 linear attention block with its real BF16 weights."""

import json
from pathlib import Path
from unittest.mock import patch
from urllib.request import Request, urlopen

import torch
from huggingface_hub import hf_hub_download, hf_hub_url
from kernels import (
    LocalLayerRepository,
    Mode,
    get_local_kernel,
    kernelize,
    use_kernel_mapping,
)
from safetensors.torch import load_file, save_file
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    Qwen4MoeTextConfig,
    Qwen4MoeTextGatedDeltaNet,
)

MODEL = "Qwen/Qwen4-35B-A3B"
REVISION = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
PREFIX = "model.language_model.layers.0.linear_attn."
ROOT = Path(__file__).resolve().parent


def metadata(name):
    path = hf_hub_download(MODEL, name, revision=REVISION)
    return json.loads(Path(path).read_text())


def read_slice(url, start, size):
    """Refuse full-shard responses, including from proxies that ignore Range."""
    end = start + size - 1
    req = Request(url, headers={"Range": f"bytes={start}-{end}"})
    with urlopen(req, timeout=90) as response:
        expected = f"bytes {start}-{end}/"
        if response.status != 206 or not response.headers.get(
            "Content-Range", ""
        ).startswith(expected):
            raise RuntimeError("Hub did not honor the requested byte range")
        data = response.read(size + 1)
        if len(data) != size:
            raise RuntimeError("Incomplete tensor data")
        return data


def weights(block):
    cache = ROOT / ".local" / f"linear-attn-0-{REVISION}.safetensors"
    if cache.exists():
        return load_file(cache)

    index = metadata("model.safetensors.index.json")["weight_map"]
    headers, state = {}, {}
    for name, target in block.state_dict().items():
        key = PREFIX + name
        url = hf_hub_url(MODEL, index[key], revision=REVISION)
        if url not in headers:
            length = int.from_bytes(read_slice(url, 0, 8), "little")
            if not 0 < length <= 10_000_000:
                raise ValueError("Unexpected safetensors header length")
            headers[url] = (8 + length, json.loads(read_slice(url, 8, length)))
        base, header = headers[url]
        spec = header[key]
        start, end = spec["data_offsets"]
        if (
            spec["dtype"] != "BF16"
            or spec["shape"] != list(target.shape)
            or end - start != target.numel() * 2
        ):
            raise ValueError(f"Unexpected metadata for {key}")
        data = read_slice(url, base + start, end - start)
        state[name] = torch.frombuffer(bytearray(data), dtype=torch.bfloat16).view_as(
            target
        )
    cache.parent.mkdir(exist_ok=True)
    save_file(state, cache)
    return state


@torch.inference_mode()
def main():
    config = Qwen4MoeTextConfig.from_dict(metadata("config.json")["text_config"])
    block = Qwen4MoeTextGatedDeltaNet(config, layer_idx=0).bfloat16().eval()
    block.load_state_dict(weights(block))
    block.cuda()
    torch.manual_seed(42)
    inputs = [
        torch.randn(1, n, config.hidden_size, device="cuda", dtype=torch.bfloat16)
        for n in (1, 64)
    ]
    reference = [block(x) for x in inputs]
    original = block.norm.forward
    repo = LocalLayerRepository(repo_path=ROOT / "build", layer_name="RMSNormGated")
    with use_kernel_mapping({"RMSNormGated": {"cuda": repo}}):
        kernelize(block.norm, mode=Mode.INFERENCE, use_fallback=False)
    if block.norm.forward == original:
        raise RuntimeError("The RMSNormGated forward was not replaced")

    # A successful module replacement alone does not prove the fast path ran.
    jit = get_local_kernel(ROOT / "build").op._gated_rms
    for x, expected in zip(inputs, reference):
        with patch.object(jit, "run", wraps=jit.run) as launch:
            actual = block(x)
        launch.assert_called_once()
        torch.testing.assert_close(actual, expected, atol=1e-3, rtol=1.6e-2)
        print(
            json.dumps(
                {
                    "model": MODEL,
                    "revision": REVISION,
                    "block": PREFIX.rstrip("."),
                    "tokens": x.size(1),
                    "dtype": str(x.dtype),
                    "seed": 42,
                    "max_abs": (actual - expected).abs().max().item(),
                    "triton_launches": launch.call_count,
                    "mismatches": (actual != expected).sum().item(),
                }
            )
        )


if __name__ == "__main__":
    main()
