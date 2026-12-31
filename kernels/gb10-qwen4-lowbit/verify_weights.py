"""Offline, exhaustive weight validation. Never imported by deployed kernels."""

import gc
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from transformers.models.qwen4_moe import modeling_qwen4_moe as m

from accuracy import bits

PREFIX = "model.language_model.layers."
NGRAM = PREFIX + "1.ple.ple_embedding.ngram_embedding"


def same(a, b, name):
    if a.shape != b.shape or a.dtype != b.dtype or not torch.equal(bits(a), bits(b)):
        raise RuntimeError(f"BF16 bit mismatch at {name}")


def _release():
    gc.collect()
    torch.cuda.empty_cache()


def _read(reader, name, shape, device):
    return reader.tensor(name, shape, torch.bfloat16).clone().to(device)


def _check_linear(api, w, name, reader, shape):
    if reader is not None:
        ref = _read(reader, name, shape, w.low.device)
    else:
        ref = w.reference().view(shape)
    same(ref, api.kernels.unpack(w).view(shape), name)
    return ref


def _parameter(tensor):
    return torch.nn.Parameter(tensor, requires_grad=False)


def _matrices(api, model, reader):
    totals = {"experts": 0, "dense": 0}
    for i, layer in enumerate(model.model.language_model.layers):
        packed = layer.mlp.experts
        if reader is None:
            with torch.device("meta"):
                original = m.Qwen4MoeTextExperts(packed.config)
        for key, w in (("gate_up_proj", packed.up), ("down_proj", packed.down)):
            name = f"{PREFIX}{i}.mlp.experts.{key}"
            ref = _check_linear(api, w, name, reader, w.shape)
            totals["experts"] += ref.numel()
            if reader is None:
                setattr(original, key, _parameter(ref))
            del ref
        if reader is None:
            layer.mlp.experts = original.eval()
        if not (i + 1) % 10:
            print("checked experts", i + 1, flush=True)
    for name, layer in list(model.named_modules()):
        if type(layer) is not api.PackedLinear:
            continue
        shape = (layer.out_features, layer.in_features)
        ref = _check_linear(api, layer.packed, name + ".weight", reader, shape)
        totals["dense"] += ref.numel()
        if reader is None:
            linear = torch.nn.Linear(shape[1], shape[0], bias=False, device="meta")
            linear.weight = _parameter(ref)
            model.set_submodule(name, linear.eval())
        del ref
    return totals


def _table(api, model, reader, temp):
    ple = model.model.language_model.layers[1].ple.ple_embedding
    table = ple.ngram_embedding
    rows = table.num_embeddings
    if rows != api.loader.ROWS:
        raise RuntimeError("Unexpected PLE dimensions")
    size = rows // 128
    path = temp / "restored.bf16"
    if reader is None:
        dense = torch.from_file(
            str(path), shared=True, size=rows * 128, dtype=torch.bfloat16
        ).view(rows, 128)
    for shard in range(128):
        name = f"{NGRAM}.shard_{shard}.weight"
        if reader is not None:
            w = reader.tensor(name, (size, 128), torch.bfloat16)
        for begin in range(0, size, 131072):
            start = shard * size + begin
            count = min(size - begin, 131072)
            ids = torch.arange(start, start + count, device=table.weight.device)
            if reader is None:
                ref = table.reference(ids)
                dense[start : start + count].copy_(ref.cpu())
            else:
                ref = w[begin : begin + count].clone().to(ids.device)
            same(table(ids), ref, name)
            del ref
        if not (shard + 1) % 32:
            print("checked PLE", shard + 1, flush=True)
    if reader is None:
        with path.open("r+b") as f:
            os.fsync(f.fileno())
            os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        original = torch.nn.Embedding(rows, 128, device="meta")
        original.weight = _parameter(dense)
        ple.ngram_embedding = original.eval()
    return rows * 128


@torch.inference_mode(False)
@torch.no_grad()
def verify(api, model, root, private, *, lossless):
    """Compare lossless tensors to source, or reinstall a separately decoded model.

    The low-bit reference uses eager shifts, indexing and PyTorch arithmetic.
    The lossless reference is always the original safetensors, including PLE.
    """
    reader = api.loader._Shards(root) if lossless else None
    _release()
    with TemporaryDirectory(dir=private) as directory:
        # Free the quantized table before growing the routed experts.
        entries = _table(api, model, reader, Path(directory))
    _release()
    dense_names = {
        name + ".weight"
        for name, part in model.named_modules()
        if type(part) is api.PackedLinear
    }
    totals = _matrices(api, model, reader)
    totals["ple"] = entries
    _release()
    if reader is None:
        reader = api.loader._Shards(root)
        reader.remaining.difference_update(dense_names)
        for i in range(40):
            for projection in ("gate_up_proj", "down_proj"):
                reader.remaining.remove(f"{PREFIX}{i}.mlp.experts.{projection}")
        for i in range(128):
            reader.remaining.remove(f"{NGRAM}.shard_{i}.weight")
    remaining = model.state_dict()
    other = 0
    for name in sorted(reader.remaining):
        t = remaining[name]
        ref = reader.tensor(name, t.shape, t.dtype)
        same(t, ref.clone().to(t.device), name)
        other += t.numel()
    totals["unchanged_and_buffers"] = other
    if reader.remaining:
        raise RuntimeError("Unverified input")
    if not lossless and (
        sum(t.numel() for t in model.parameters()) != api.loader.PARAMETERS
        or any(
            isinstance(
                t,
                (
                    api.PackedLinear,
                    api.model.PackedExperts,
                    api.embedding.PackedEmbedding,
                ),
            )
            for t in model.modules()
        )
        or any(t.is_meta for t in model.state_dict().values())
    ):
        raise RuntimeError("Incomplete reference materialization")
    return {"checked": totals, "different_elements": 0}
