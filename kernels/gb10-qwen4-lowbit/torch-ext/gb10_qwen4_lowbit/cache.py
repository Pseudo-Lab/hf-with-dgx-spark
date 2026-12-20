"""One-file local cache of converted Qwen4 tensors. No executable serialization."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from . import dense as linear
from . import partial
from .checks import PROJECTIONS, qualify
from .embedding import PackedEmbedding, qualify_embedding
from .loader import ROWS, _blank
from .model import PackedExperts, layout
from .packing import Packed

FORMAT = "gb10-qwen4-lowbit-v1"
TRELLIS = "gb10-qwen4-lowbit-trellis-v1"
CYCLIC = "gb10-qwen4-lowbit-tailbit-v1"
PARITY = "gb10-qwen4-lowbit-parity-v1"
PARTIAL = "gb10-qwen4-lowbit-partial-v1"
MICRO = "gb10-qwen4-lowbit-microscale-v1"
BLEND = "gb10-qwen4-lowbit-microscale-cyclic-v1"


def _check_micro(spec, plan, *, blend=False):
    keys = {"plan", "group", "compact", "ple_bits", "dense"}
    if blend:
        keys.add("cyclic_group")
    if not (
        type(blend) is bool
        and layout(spec.get("plan", ())) == plan
        and {b for pair in plan for b in pair} == ({3, 4} if blend else {4})
        and (
            not blend
            or (type(spec.get("cyclic_group")) is int and spec["cyclic_group"] == 128)
        )
        and type(spec.get("group")) is int
        and spec["group"] == 32
        and spec.get("compact") is True
        and spec.get("ple_bits") == 3
        and type(spec.get("ple_bits")) is int
        and spec.get("dense") == "hybrid"
        and set(spec) == keys
    ):
        raise ValueError("Invalid microscale cache layout")


def _mask(fmt, spec, plan):
    if fmt != PARTIAL:
        if "h16_mask" in spec:
            raise ValueError("Unexpected H16 mask in a uniform cache")
        return None
    if (
        spec.get("sign_code") != "h16"
        or any(b != 3 for pair in plan for b in pair)
        or type(spec.get("group")) is not int
        or spec["group"] != 128
        or spec.get("compact") is not True
    ):
        raise ValueError("Partial parity requires compact cyclic W3 and H16")
    return partial.normalize(spec.get("h16_mask"))


def save_cache(model, path):
    """Write a new safetensors file. Keep this private, like the source weights."""
    path = Path(path)
    if path.suffix != ".safetensors" or path.exists():
        raise ValueError("Expected a new .safetensors file")
    from . import nested, signed_tables

    signed = getattr(model, "_gb10_signed", None)
    if any(
        (getattr(w, "lane_words", False) or getattr(w, "fragment_words", False))
        and not (signed is not None and type(w) is nested.Expert)
        for w in model.modules()
    ):
        raise ValueError("Save the portable cache before interleaving")
    layers = model.model.language_model.layers
    table = layers[1].ple.ple_embedding.ngram_embedding
    if not isinstance(table, PackedEmbedding) or any(
        not isinstance(layer.mlp.experts, PackedExperts) for layer in layers
    ):
        raise ValueError("Convert both the experts and the n-gram table before saving")
    if signed is not None:
        signed_tables.validate(model, signed)
        return _write(model, path, signed_tables.metadata(signed))
    assignment = getattr(model, "_gb10_expert_mask", None)
    if assignment is not None:
        from . import expert_store

        expert_store.validate(model, assignment)
        return _write(model, path, expert_store.metadata(assignment))
    pairs = [(layer.mlp.experts.up, layer.mlp.experts.down) for layer in layers]
    trellis = getattr(table, "trellis", False)
    if any(
        getattr(w, "trellis", False) != (trellis and w.bits < 4)
        for pair in pairs
        for w in pair
    ):
        raise ValueError("Inconsistent trellis cache")
    formats = {
        getattr(w, "cyclic", False)
        for pair in pairs
        for w in pair
        if getattr(w, "trellis", False)
    }
    if len(formats) > 1:
        raise ValueError("Mixed circular and linear trellises")
    codes = {getattr(w, "scheme", None) for pair in pairs for w in pair}
    mask = getattr(model, "_gb10_h16_mask", None)
    if mask is not None:
        mask = partial.normalize(mask)
        partial.validate([layer.mlp.experts for layer in layers], mask, portable=True)
        sign_code = "h16"
    elif len(codes) != 1:
        raise ValueError("Use select_h16_ before saving a partial cache")
    else:
        sign_code = codes.pop()
    if sign_code is not None and mask is None:
        from . import parity

        if sign_code not in parity.SCHEMES or formats != {True}:
            raise ValueError("Unsupported parity cache")
        for pair in pairs:
            for w in pair:
                w._check()
    micro = any(getattr(w, "microscale", False) for pair in pairs for w in pair)
    blend = micro and any(w.bits != 4 for pair in pairs for w in pair)
    if micro:
        from . import microscale

        if not trellis or mask is not None:
            raise ValueError("Use the original W3 n-gram table with P4")
        microscale.inspect([layer.mlp.experts for layer in layers], native=False)
    modes = {
        (
            32 if micro else w.group,
            micro or getattr(w, "trellis", False) or w.scale.dtype == torch.int16,
        )
        for pair in pairs
        for w in pair
    }
    if len(modes) != 1:
        raise ValueError("Expected one group size and metadata format")
    group, compact = modes.pop()
    meta = {
        "format": BLEND
        if blend
        else MICRO
        if micro
        else PARTIAL
        if mask is not None
        else PARITY
        if sign_code is not None
        else CYCLIC
        if formats == {True}
        else TRELLIS
        if trellis
        else FORMAT,
        "layout": json.dumps(
            {
                "plan": [[a.bits, b.bits] for a, b in pairs],
                **({"sign_code": sign_code} if sign_code is not None else {}),
                **({"h16_mask": list(mask)} if mask is not None else {}),
                **({"cyclic_group": 128} if blend else {}),
                "group": group,
                "compact": compact,
                "ple_bits": table.bits,
                "dense": getattr(model, "_gb10_dense", None),
            }
        ),
    }
    if micro:
        spec = json.loads(meta["layout"])
        _check_micro(spec, layout(spec["plan"]), blend=blend)
    _write(model, path, meta)


def _write(model, path, meta):
    from safetensors.torch import save_file

    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as folder:
        staged = Path(folder) / "weights.safetensors"
        # Pre-touch CPU pages before the large device-to-host transfers on UMA.
        state = {}
        for name, value in model.state_dict().items():
            host = torch.zeros_like(value, device="cpu")
            host.copy_(value)
            state[name] = host
        save_file(state, str(staged), metadata=meta)
        staged.chmod(0o600)
        os.link(staged, path)


@torch.inference_mode(False)
@torch.no_grad()
def load_cache(root, path):
    """Use the original snapshot's configuration and a local converted tensor file."""
    from safetensors import safe_open

    from . import expert_store, signed_tables

    device = torch.device("cuda", torch.cuda.current_device())
    with safe_open(path, framework="pt", device="cpu") as file:
        meta = file.metadata() or {}
        signed = meta.get("format") == signed_tables.FORMAT
        per_expert = meta.get("format") == expert_store.FORMAT
        coded = meta.get("format") in (PARITY, PARTIAL)
        blend = per_expert or meta.get("format") == BLEND
        cyclic = coded or blend or meta.get("format") == CYCLIC
        micro = blend or meta.get("format") == MICRO
        trellis = signed or micro or cyclic or meta.get("format") == TRELLIS
        if not trellis and meta.get("format") != FORMAT:
            raise ValueError("Expected a gb10-qwen4-lowbit cache")
        if signed:
            profile = signed_tables.parsed(meta)
            bits = signed_tables.width(profile)
            spec = {
                "plan": bits,
                "group": 128,
                "compact": True,
                "dense": "hybrid",
                "ple_bits": bits,
            }
        elif per_expert:
            assignment = expert_store.layout(meta)
            choices = expert_store.widths(assignment)
            spec = {
                "plan": expert_store.plan(assignment),
                "group": 128,
                "compact": True,
                "dense": "hybrid",
                "ple_bits": 3,
            }
        else:
            spec = json.loads(meta["layout"])
        plan = layout(spec["plan"])
        mask = _mask(meta["format"], spec, plan)
        group, compact = spec["group"], spec["compact"]
        if type(compact) is not bool or group not in (32, 64, 128):
            raise ValueError("Unsupported metadata")
        sign_code = spec.get("sign_code")
        if coded:
            from . import parity

            if (
                type(sign_code) is not str
                or sign_code not in parity.SCHEMES
                or group != 128
                or not compact
                or any(b not in (2, 3) for pair in plan for b in pair)
            ):
                raise ValueError("Invalid parity cache layout")
        elif "sign_code" in spec:
            raise ValueError("Unexpected residual code")
        if micro:
            from . import microscale

            if not per_expert:
                _check_micro(spec, plan, blend=blend)
            microscale.qualify(device)
            if blend:
                qualify(device, 3, 128, True, trellis=True, cyclic=True)
        for bits in sorted(
            {width for pair in plan for width in pair}
            if not micro and not signed
            else set()
        ):
            qualify(
                device,
                bits,
                group,
                compact,
                trellis=trellis and bits <= 3,
                cyclic=cyclic and bits <= 3,
                scheme=sign_code,
            )
        if mask is not None:
            qualify(device, 3, 128, True, trellis=True, cyclic=True)
        if trellis:
            from . import trellis as tc

            if (
                not compact
                or (not micro and group not in (64, 128))
                or spec["ple_bits"] not in (2, 3)
            ):
                raise ValueError("Unsupported trellis cache metadata")
            tc.qualify_table(device, spec["ple_bits"])
        else:
            qualify_embedding(device, spec["ple_bits"])
        model = _blank(Path(root), device)
        layers = model.model.language_model.layers
        for i, (layer, pair) in enumerate(zip(layers, plan, strict=True)):
            if signed:
                up, down = [
                    signed_tables.empty(shape, profile) for shape in PROJECTIONS
                ]
                layer.mlp.experts = PackedExperts(layer.mlp.experts, up, down)
                continue
            if per_expert:
                up, down = [
                    expert_store.empty(shape, choices[2 * i + side])
                    for side, shape in enumerate(PROJECTIONS)
                ]
                layer.mlp.experts = PackedExperts(layer.mlp.experts, up, down)
                continue
            up, down = [
                microscale.Expert(shape, "meta")
                if micro and b == 4
                else tc.Expert(shape, b, 128 if blend else group, "meta", cyclic=cyclic)
                if trellis and b <= 3
                else Packed(shape, b, group, "meta", compact=compact)
                for shape, b in zip(PROJECTIONS, pair)
            ]
            if coded and (mask is None or mask[i] & 2):
                up = parity.Coded.empty(up, sign_code)
            if coded and (mask is None or mask[i] & 1):
                down = parity.Coded.empty(down, sign_code)
            layer.mlp.experts = PackedExperts(layer.mlp.experts, up, down)
        layers[1].ple.ple_embedding.ngram_embedding = (
            tc.Table if trellis else PackedEmbedding
        )(ROWS, spec["ple_bits"], "meta")
        mode = spec.get("dense")
        linear.install(model, mode, linear.prepare(model, mode, device, empty=True))
        expected = model.state_dict()
        if set(file.keys()) != set(expected):
            raise ValueError("Unexpected cached tensor names")
        for name, t in expected.items():
            value = file.get_tensor(name)
            if value.shape != t.shape or value.dtype != t.dtype:
                raise ValueError(f"Invalid cached tensor {name}")
            # Stage CPU mappings in bounded copies, even for the large table.
            data = torch.empty_like(t, device=device)
            for dest, src in zip(
                data.flatten().split(2**26), value.flatten().split(2**26)
            ):
                dest.copy_(src.clone())
            parent, key = name.rsplit(".", 1)
            module = model.get_submodule(parent)
            if key in module._parameters:
                data = torch.nn.Parameter(data, requires_grad=False)
            setattr(module, key, data)
        for parent, key in linear.targets(model, mode):
            proj = getattr(parent, key)
            proj._storage = proj._signature()
        for layer in layers:
            packed = layer.mlp.experts
            if coded and mask is None:
                packed.up._check()
                packed.down._check()
            packed._storage = packed._signature()
        if mask is not None:
            partial.validate(
                [layer.mlp.experts for layer in layers], mask, portable=True
            )
            model._gb10_h16_mask = mask
    if any(t.is_meta for t in (*model.parameters(), *model.buffers())):
        raise RuntimeError("Incomplete cache")
    if signed:
        model._gb10_signed = profile
        signed_tables.validate(model.eval(), profile)
    if per_expert:
        model._gb10_expert_mask = assignment
        expert_store.validate(model.eval(), assignment)
    return model.eval()
