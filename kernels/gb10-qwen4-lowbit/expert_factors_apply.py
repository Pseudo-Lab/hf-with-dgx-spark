"""Load a private W3 cache with optional offline-fitted down factors."""

import safetensors.torch
import torch

import expert_factors_check as fit
import study
from cyclic_weights import digest
from expert_factors_check import ev


def copy_factors(down, values, row, mode):
    """Verify both sources and all incoming bytes before updating one layer."""
    ev.check(
        down.bits == 3
        and down.group == 128
        and down.cyclic
        and tuple(down.shape) == (256, 2048, 512)
        and not getattr(down, "fragment_words", False),
        "Expected fresh cyclic W3",
    )
    ev.check(
        set(values) == set(fit.SIZES) and mode in fit.MODES, "Wrong factor selection"
    )
    updates = []
    for key, buf in ((mode, down.scale), ("column", down.column)):
        t = values[key]
        record = row["values"][key]
        ev.check(
            t.dtype == buf.dtype == torch.float16
            and t.shape == buf.shape
            and t.is_contiguous()
            and buf.is_contiguous()
            and torch.isfinite(t).all().item()
            and digest(t) == record["output"]
            and digest(buf) == record["input"],
            "Different source or fit",
        )
        updates.append((buf, t, record))
    for buf, t, record in updates:
        buf.copy_(t)
        ev.check(digest(buf) == record["output"], "Wrong factor on device")


def matches(api, part, witness, field):
    idx = torch.tensor([witness["expert"]], dtype=torch.long, device=part.low.device)
    val = api.kernels.unpack(part, idx)
    result = digest(val[0])
    ev.check(
        val.dtype == torch.bfloat16 and result == field, "Different decoded expert"
    )
    return result


@torch.inference_mode()
def load(api, root, private, inputs, mode):
    ev.check(mode in ("ring-mid", *fit.MODES), "Unknown factor set")
    d = fit.read(inputs, True)
    source = private / "ring-mid.safetensors"
    ev.check(study.file_hash(source) == d["cache"], "Different W3 cache")
    model = api.load_cache(root, source)
    nbytes = sum(t.nbytes for t in model.state_dict().values())
    witness = ev.read(inputs / "expert-moments" / "sample.json")
    proof = []
    for i, (layer, row, w) in enumerate(
        zip(model.model.language_model.layers, d["rows"], witness["rows"], strict=True)
    ):
        up, down = layer.mlp.experts.up, layer.mlp.experts.down
        before = matches(api, down, w, w["cases"]["base"]["down"])
        if mode != "ring-mid":
            path = private / "expert-factors" / f"layer{i}.safetensors"
            ev.check(study.file_hash(path) == row["file"], "Changed factor file")
            values = safetensors.torch.load_file(path, device="cpu")
            copy_factors(down, values, row, mode)
        key = "base" if mode == "ring-mid" else mode
        proof.append(
            [
                before,
                matches(api, down, w, w["cases"][key]["down"]),
                matches(api, up, w, w["up"]),
            ]
        )
    ev.check(
        sum(t.nbytes for t in model.state_dict().values()) == nbytes, "Storage changed"
    )
    return model, {
        "cache": d["cache"],
        "factors": d["verified"],
        "bytes": nbytes,
        "proof": proof,
        "mode": mode,
    }
