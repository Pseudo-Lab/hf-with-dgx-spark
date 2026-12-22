"""Stream the pinned, local Qwen4 safetensors checkpoint without dense model residency."""

import json
from pathlib import Path

import torch

from . import analytic, lossless, moments
from . import dense as linear
from .checks import PROJECTIONS, qualify
from .embedding import PackedEmbedding, fill, qualify_embedding
from .model import PackedExperts, layout
from .packing import pack

PREFIX = "model.language_model.layers."
NGRAM = PREFIX + "1.ple.ple_embedding.ngram_embedding"
ROWS = 160003584
PARAMETERS = 55964637040


def _blank(root, device):
    from transformers import (
        AutoConfig,
        GenerationConfig,
        Qwen4MoeForConditionalGeneration,
    )
    from transformers.models.qwen4_moe import modeling_qwen4_moe as m

    cfg = AutoConfig.from_pretrained(root, local_files_only=True)
    if (
        cfg.model_type != "qwen4_moe"
        or cfg.text_config.num_hidden_layers != 40
        or cfg.text_config.num_experts != 256
        or cfg.text_config.hidden_act != "silu"
        or cfg.text_config.hidden_size != 2048
        or cfg.text_config.num_experts_per_tok != 8
        or cfg.text_config.moe_intermediate_size != 512
    ):
        raise ValueError("Expected Qwen/Qwen4-35B-A3B")
    with torch.device("meta"):
        model = Qwen4MoeForConditionalGeneration._from_config(
            cfg,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            experts_implementation="auto",
        )
    if sum(p.numel() for p in model.parameters()) != PARAMETERS:
        raise RuntimeError("Unexpected model layout")
    # The four non-persistent RoPE buffers are absent from the checkpoint.
    model.model.visual.rotary_emb = m.Qwen4MoeVisionRotaryEmbedding(
        cfg.vision_config
    ).to(device)
    model.model.language_model.rotary_emb = m.Qwen4MoeTextRotaryEmbedding(
        cfg.text_config
    ).to(device)
    model.generation_config = GenerationConfig.from_pretrained(
        root, local_files_only=True
    )
    return model.eval()


class _Shards:
    def __init__(self, root):
        self.root = root
        self.files = json.loads((root / "model.safetensors.index.json").read_text())[
            "weight_map"
        ]
        self.remaining = {k for k in self.files if not k.startswith("mtp.")}
        if len(set(self.files.values())) != 33:
            raise ValueError("Expected 33 original Qwen4 shards")

    def tensor(self, name, shape, dtype, *, device=None, backend=None):
        from safetensors import safe_open

        self.remaining.remove(name)
        filename = self.files[name]
        if Path(filename).name != filename or not filename.endswith(".safetensors"):
            raise ValueError("Expected a local safetensors basename")
        options = {} if backend is None else {"backend": backend}
        with safe_open(
            self.root / filename,
            framework="pt",
            device="cpu" if device is None else str(device),
            **options,
        ) as f:
            if device is not None:
                part = f.get_slice(name)
                if tuple(part.get_shape()) != tuple(shape) or part.get_dtype() != {
                    torch.bfloat16: "BF16",
                    torch.int64: "I64",
                }.get(dtype):
                    raise ValueError(f"Unexpected tensor signature for {name}")
            w = f.get_tensor(name)
            if device is not None and w.device != device:
                raise ValueError("Checkpoint did not load onto the selected device")
            if w.shape != shape or w.dtype != dtype:
                raise ValueError(f"Unexpected tensor signature for {name}")
            return w


@torch.no_grad()
def load_microscale(root, *, bits=4, lookup=True, rust_table=True):
    """Pack experts into P4 or a per-projection mixture of cyclic W3 and P4.

    Set lookup=False for the direct reference encoder. Both searches use
    identical tie order, parity, fit costs and payload layout.
    Set rust_table=False to use the original signed PLE scale search.
    With bits=4 every block of 32 weights fits in 128 bits. A 40-pair
    plan can select cyclic W3 (with FP16 scales) on either projection.

    Use W3 signed trellis PLE and hybrid dense projections, as for ring-mid.
    The original BF16 model and this quantized target have distinct outputs.
    """
    if type(lookup) is not bool:
        raise ValueError("Use a boolean for P4 table lookup")
    plan = layout(bits)
    if {b for pair in plan for b in pair} not in ({4}, {3, 4}):
        raise ValueError("Use P4 or a mixture of cyclic W3 and P4")
    return _load(
        root,
        bits=plan,
        ple_bits=3,
        dense="hybrid",
        compact=True,
        group=128,
        weighted=True,
        trellis=True,
        signed_scales=True,
        cyclic=True,
        closed_search=True,
        micro=True,
        micro_lookup=lookup,
        rust_table=rust_table,
    )


def load_lossless(
    root,
    *,
    dense="all",
    rust_pack=False,
    direct_read=None,
    mapped_grams=False,
    mapped_pack=False,
    expert_pages=None,
    pinned_experts=False,
):
    """Preserve BF16 bits in experts, PLE and selected projections.

    rust_pack uses a CUDA Rust encoder for the same portable layout.
    direct_read="mmap" or "pread" asks safetensors to stage a CUDA tensor
    through its own pinned host buffer, skipping the extra CPU clone.
    mapped_grams keeps the original BF16 n-gram files mapped for the life
    of a GB10 worker. A C11 host callback copies selected rows into pinned
    memory on each replay. The checkpoint must remain immutable until exit.
    mapped_pack implies rust_pack and streams experts from immutable files
    through a bounded CPU copy checked at import. direct_read then applies only
    to the other tensors. expert_pages="read" reads one byte from each
    page before CUDA instead of issuing a read hint. "populate-read"
    applies both. None keeps mapped_pack's original read hints.
    pinned_experts=True makes the Rust encoder read its own pinned CPU
    copy directly. Only supported with mapped_pack. No file pointer is
    registered or passed to CUDA.
    """
    if type(mapped_pack) is not bool:
        raise ValueError("Use a boolean mapped_pack")
    if type(pinned_experts) is not bool or (pinned_experts and not mapped_pack):
        raise ValueError("pinned_experts requires a boolean and mapped_pack=True")
    if expert_pages is not None and not (
        mapped_pack
        and type(expert_pages) is str
        and expert_pages in ("read", "populate-read")
    ):
        raise ValueError(
            "Use expert_pages='read' or 'populate-read' with mapped_pack=True"
        )
    if type(mapped_grams) is not bool:
        raise ValueError("Use a boolean mapped_grams")
    if type(rust_pack) is not bool or (
        direct_read is not None
        and (type(direct_read) is not str or direct_read not in ("mmap", "pread"))
    ):
        raise ValueError(
            "Use a boolean rust_pack and direct_read=None, 'mmap' or 'pread'"
        )
    return _load(
        root,
        bits=12,
        ple_bits=12,
        group=128,
        dense=dense,
        exact=True,
        rust_pack=rust_pack or mapped_pack,
        direct_read=direct_read,
        map_grams=mapped_grams,
        map_pack=mapped_pack,
        expert_pages=expert_pages,
        pinned_experts=pinned_experts,
    )


def load_quantized(
    root,
    *,
    bits,
    ple_bits,
    group=128,
    iterations=3,
    steps=8,
    starts=4,
    compact=False,
    dense=None,
    weighted=False,
    coupled=False,
    trellis=False,
    signed_scales=False,
    cyclic=False,
    closed_search=False,
    sign_code=None,
    polish=False,
    fit_pairs=False,
    h16_mask=None,
    rust_table=True,
):
    """Read a local pinned snapshot. Set ple_bits=None to keep the BF16 CPU table.

    trellis=True uses 16-state W2/W3 experts and PLE under the channel plan.
    signed_scales=True compares reflected paths before storing the same format.
    rust_table accelerates conversion of signed W3 PLE rows on GB10.
    cyclic=True closes each W2/W3 expert path and uses a distinct cache format.
    closed_search=True evaluates all 16 possible initial states after fitting
    each signed cyclic expert with 128 values per scale.
    sign_code="h16" or "e4" adds a calibration-free parity residual to each expert.
    fit_pairs=True adjusts W3 pair tables and multipliers at fixed symbols.
    polish=True refits W3 H16 using the same checkpoint and payload size.
    h16_mask keeps H16 only on selected matrices (bit 1 gate/up, bit 0 down).
    Conversion happens layer by layer. The source files are never modified.
    """
    return _load(
        root,
        bits=bits,
        ple_bits=ple_bits,
        group=group,
        iterations=iterations,
        steps=steps,
        starts=starts,
        compact=compact,
        dense=dense,
        weighted=weighted,
        coupled=coupled,
        trellis=trellis,
        signed_scales=signed_scales,
        cyclic=cyclic,
        closed_search=closed_search,
        sign_code=sign_code,
        polish=polish,
        fit_pairs=fit_pairs,
        h16_mask=h16_mask,
        rust_table=rust_table,
    )


@torch.inference_mode(False)
@torch.no_grad()
def _load(
    root,
    *,
    bits,
    ple_bits,
    group,
    iterations=3,
    steps=8,
    starts=4,
    compact=False,
    dense=None,
    exact=False,
    rust_pack=False,
    direct_read=None,
    map_grams=False,
    map_pack=False,
    expert_pages=None,
    pinned_experts=False,
    weighted=False,
    coupled=False,
    trellis=False,
    signed_scales=False,
    cyclic=False,
    closed_search=False,
    sign_code=None,
    polish=False,
    fit_pairs=False,
    h16_mask=None,
    micro=False,
    micro_lookup=True,
    rust_table=True,
    expert_mask=None,
    signed_pack=None,
):
    device = torch.device("cuda", torch.cuda.current_device())
    root = Path(root)
    if type(rust_table) is not bool:
        raise ValueError("Use a boolean for the signed PLE encoder")
    if type(weighted) is not bool or (exact and weighted):
        raise ValueError("Channel weighting requires a lossy expert layout")
    if type(coupled) is not bool or (coupled and not (compact and weighted)):
        raise ValueError("Cross-channel correction needs compact, weighted experts")
    plan = [(12, 12)] * 40 if exact else layout(bits)
    if type(closed_search) is not bool or (
        closed_search and not (cyclic and signed_scales and group == 128)
    ):
        raise ValueError("Closed search requires signed cyclic experts with group 128")
    if type(cyclic) is not bool or (cyclic and not trellis):
        raise ValueError("Circular paths require trellis conversion")
    if type(signed_scales) is not bool or (signed_scales and not trellis):
        raise ValueError("Signed scales require trellis conversion")
    if type(trellis) is not bool or (
        trellis
        and not (
            weighted
            and not coupled
            and group in (64, 128)
            and compact
            and ple_bits in (2, 3)
            and iterations == 3
            and steps == 8
            and starts == 4
        )
    ):
        raise ValueError(
            "Use a compact weighted plan with W2/W3 PLE for trellis conversion"
        )
    if h16_mask is not None:
        from . import partial

        h16_mask = partial.normalize(h16_mask)
        if sign_code != "h16" or any(v != 3 for pair in plan for v in pair):
            raise ValueError("Partial residuals require W3 + H16")
    if type(fit_pairs) is not bool or (
        fit_pairs
        and (
            not closed_search
            or sign_code is not None
            or any(v != 3 for pair in plan for v in pair)
        )
    ):
        raise ValueError(
            "Pair refit requires all W3, closed search and no residual data"
        )
    if type(polish) is not bool or (
        polish and (sign_code != "h16" or any(v != 3 for pair in plan for v in pair))
    ):
        raise ValueError("Weight refinement requires W3 H16 for every expert")
    if sign_code is not None:
        from . import parity

        if (
            type(sign_code) is not str
            or sign_code not in parity.SCHEMES
            or not closed_search
            or any(b not in (2, 3) for pair in plan for b in pair)
        ):
            raise ValueError("Parity residuals require closed signed W2/W3 conversion")
    if trellis:
        from . import trellis as tc

        tc.qualify_table(device, ple_bits)
    if expert_mask is not None:
        from . import expert_store

        if not (
            micro
            and closed_search
            and trellis
            and dense == "hybrid"
            and ple_bits == 3
            and sign_code is None
            and not fit_pairs
            and plan == expert_store.plan(expert_mask)
        ):
            raise ValueError("Use load_expert_widths for per-expert conversion")
        choices = expert_store.widths(expert_mask)
    if micro:
        from . import microscale

        microscale.qualify(device)
    for b in sorted(
        {width for pair in plan for width in pair if not micro or width != 4}
        if signed_pack is None
        else set()
    ):
        qualify(
            device,
            b,
            group,
            compact,
            trellis=trellis and b <= 3,
            cyclic=cyclic and b <= 3,
            scheme=sign_code,
        )
    if h16_mask is not None:
        qualify(device, 3, 128, True, trellis=True, cyclic=True)
    if not trellis and not exact and ple_bits is not None:
        qualify_embedding(device, ple_bits)
    model = _blank(root, device)
    reader = _Shards(root)
    if map_grams:
        from . import mapped_grams

        if not exact or map_grams is not True:
            raise ValueError("Mapped n-grams require the lossless profile")
        mapped = mapped_grams.attach(reader, NGRAM, device)

    def read(name, shape, dtype):
        if direct_read is None:
            return reader.tensor(name, shape, dtype).clone().to(device)
        return reader.tensor(name, shape, dtype, device=device, backend=direct_read)

    layers = model.model.language_model.layers
    # Read every remaining parameter and persistent buffer. Load the original
    # gate/up and down matrices, keeping at most one layer for joint correction.
    for name, t in model.state_dict().items():
        if name.startswith(NGRAM + ".") or ".mlp.experts." in name:
            continue
        value = read(name, t.shape, t.dtype)
        parent, key = name.rsplit(".", 1)
        module = model.get_submodule(parent)
        if key in module._parameters:
            value = torch.nn.Parameter(value, requires_grad=False)
        elif key not in module._buffers:
            raise RuntimeError(f"Unexpected persistent state {name}")
        setattr(module, key, value)
    linear.install(
        model,
        dense,
        linear.prepare(model, dense, device, exact=exact, rust_pack=rust_pack),
    )
    if map_pack:
        from . import mapped_pack

        if map_pack is not True or not exact or not rust_pack:
            raise ValueError("Mapped pack requires the lossless encoder")
        mapped_pack.install(
            reader, PREFIX, layers, device, pages=expert_pages, pinned=pinned_experts
        )
    for i, pair in enumerate(() if map_pack else plan):
        matrices = []
        if (
            signed_pack is None
            and weighted
            and (not micro or 3 in pair or expert_mask is not None)
        ):
            incoming = moments.incoming(layers[i].mlp_hyper_connection.hc_norm.weight)
        prior = None
        for key, shape, b in zip(("gate_up_proj", "down_proj"), PROJECTIONS, pair):
            name = f"{PREFIX}{i}.mlp.experts.{key}"
            w = read(name, shape, torch.bfloat16)
            if signed_pack is not None:
                matrices.append(signed_pack(w))
                del w
                continue
            if expert_mask is not None:
                side = len(matrices)
                if side == 0:
                    prior = incoming
                    # Compute the down prior from the entire original gate/up pair.
                    hidden = moments.hidden(w, incoming)
                else:
                    prior = hidden
                matrices.append(
                    expert_store.pack(
                        w, prior, choices[2 * i + side], lookup=micro_lookup
                    )
                )
                del w
                continue
            if micro and b == 4:
                if key == "gate_up_proj" and pair[1] == 3:
                    # The cyclic down conversion uses the *original* up weights.
                    hidden = moments.hidden(w, incoming)
                matrices.append(microscale.pack(w, lookup=micro_lookup))
                del w
                continue
            if weighted and key == "gate_up_proj":
                prior = incoming
                hidden = moments.hidden(w, incoming)
            elif weighted:
                prior = hidden
            matrices.append(
                lossless.encode(w, rust_pack=rust_pack)
                if exact
                else tc.pack(
                    w,
                    b,
                    group,
                    prior,
                    signed_scales=signed_scales,
                    cyclic=cyclic,
                    closed_search=closed_search,
                )
                if trellis and b <= 3
                else pack(
                    w,
                    b,
                    group=group,
                    iterations=iterations,
                    steps=steps,
                    starts=starts,
                    compact=compact,
                    prior=prior,
                )
            )
            if fit_pairs:
                from .refit import refit_w3

                matrices[-1] = refit_w3(w, prior, matrices[-1])
            if sign_code is not None and (
                h16_mask is None or h16_mask[i] & (2 if key == "gate_up_proj" else 1)
            ):
                matrices[-1] = parity.encode(w, matrices[-1], prior, scheme=sign_code)
                if polish:
                    from .polish import polish_h16

                    matrices[-1] = polish_h16(w, prior, matrices[-1])
            if coupled:
                if key == "gate_up_proj":
                    source = w
                else:
                    analytic.refine(source, w, matrices[0], matrices[1], incoming)
                    del source
            del w
        mlp = layers[i].mlp
        mlp.experts = PackedExperts(mlp.experts, *matrices)
    if expert_mask is not None:
        model._gb10_expert_mask = expert_mask
    if h16_mask is not None:
        partial.validate(
            [layer.mlp.experts for layer in layers], h16_mask, portable=True
        )
        model._gb10_h16_mask = h16_mask
    ple = layers[1].ple.ple_embedding
    block = ROWS // 128

    def shards(fn=reader.tensor):
        for i in range(128):
            name = f"{NGRAM}.shard_{i}.weight"
            yield fn(name, (block, 128), torch.bfloat16)

    if map_grams:
        ple.ngram_embedding = mapped
    elif exact:
        table = lossless.VerbatimEmbedding(ROWS, device)
        table.fill(shards(read), rust_pack=rust_pack)
        ple.ngram_embedding = table
    elif trellis:
        table = tc.Table(ROWS, ple_bits, device)
        for i, w in enumerate(shards()):
            table.fill(w, i * block, signed_scales=signed_scales, rust_table=rust_table)
        ple.ngram_embedding = table
    elif ple_bits is not None:
        table = PackedEmbedding(ROWS, ple_bits, device)
        for i, w in enumerate(shards()):
            fill(table, w, i * block)
        ple.ngram_embedding = table
    else:
        original = torch.empty((ROWS, 128), device="cpu", dtype=torch.bfloat16)
        for i, w in enumerate(shards()):
            original[i * block : (i + 1) * block].copy_(w)
        ple.ngram_embedding.weight = torch.nn.Parameter(original, requires_grad=False)
    if reader.remaining or any(
        t.is_meta for t in (*model.parameters(), *model.buffers())
    ):
        raise RuntimeError("Incomplete Qwen4 import")
    if expert_mask is not None:
        expert_store.validate(model.eval(), expert_mask)
    return model.eval()
