"""One-pass, weight-only Qwen4 targets with a fixed signed lookup table."""

import torch

from . import checks, lane_tables, nested
from .signed_levels import SIGN31, WALSH84

FORMAT = "gb10-qwen4-lowbit-sign-tables-v1"
PROFILES = ("sign31", "walsh84")


def width(profile):
    if type(profile) is not str or profile not in PROFILES:
        raise ValueError("Use sign31 or walsh84")
    return 3 if profile == "sign31" else 2


def metadata(profile):
    width(profile)
    return {"format": FORMAT, "profile": profile}


def parsed(meta):
    profile = meta.get("profile")
    if meta != metadata(profile):
        raise ValueError("Unexpected signed-table cache metadata")
    return profile


def levels(profile, device):
    data = SIGN31 if width(profile) == 3 else WALSH84
    pairs = list(data)
    if len(pairs) < 64:
        pairs.extend(data[j % 8] for j in range(len(data), 64))
    even = torch.tensor(pairs, dtype=torch.int32, device=device).short()
    return torch.stack((even, even ^ -32768), dim=1).view(torch.bfloat16).flatten(0, 1)


def dictionary(profile, device):
    # Independent of the large assignment LUT. Regenerate only the 2 KiB
    # needed by each decoder when checking a saved model.
    v = levels(profile, device)
    if width(profile) == 2:
        v = v.repeat(1, 2)
    words = v.view(torch.uint8).view(128, 8, 2).transpose(1, 2).contiguous()
    words[1::2].view(64, 16).copy_(
        lane_tables._sign_masks(device, sign128=True, walsh=profile == "walsh84")
    )
    return words.view(torch.int32).flatten()


def empty(shape, profile):
    n, m, k = shape
    b = width(profile)
    p = n * m * k // 32
    count = p * 31 // 8 if b == 3 else p * 2 + lane_tables._packet_words(p)
    proj = lane_tables.Projection(
        shape,
        b,
        torch.empty(count, dtype=torch.int32, device="meta"),
        torch.empty(512, dtype=torch.int32, device="meta"),
        False,
        walsh=b == 2,
        sign128=True,
        radix84=b == 2,
    )
    return nested.Expert(proj, grouped=True)


def validate(model, profile):
    """Validate all addresses and dictionaries once outside graph capture."""
    from .model import PackedExperts
    from .trellis import Table

    bits = width(profile)
    text = model.model.language_model
    blocks = text.layers
    device = text.embed_tokens.weight.device
    if (
        model.training
        or len(blocks) != 40
        or getattr(model, "_gb10_dense", None) != "hybrid"
    ):
        raise ValueError("Expected the signed Qwen4 target in eval mode")
    lane_tables._ready(device)
    table = blocks[1].ple.ple_embedding.ngram_embedding
    if type(table) is not Table or table.bits != bits or table.weight.device != device:
        raise ValueError("Expected a matching trellis embedding")
    book = dictionary(profile, device)
    seen = set()
    verified = []
    for block in blocks:
        layer = block.mlp.experts
        if (
            type(layer) is not PackedExperts
            or layer.training
            or layer._storage != layer._signature()
        ):
            raise ValueError("Unexpected expert state")
        for w, shape in zip((layer.up, layer.down), checks.PROJECTIONS, strict=True):
            if (
                type(w) is not nested.Expert
                or w.grouped is not True
                or w.panel is not False
                or w.stream is not False
            ):
                raise ValueError("Unexpected signed expert layout")
            op = w.view()
            if (
                type(op) is not lane_tables.Projection
                or op.validate() != shape
                or op.low.device != device
                or op.bits != bits
                or op.padded
                or op.pairs
                or op.exceptions
                or not op.sign128
                or op.walsh != (bits == 2)
                or op.radix84 != (bits == 2)
                or op.striped
                or op.low.untyped_storage().data_ptr() in seen
            ):
                raise ValueError("Changed signed projection")
            seen.add(op.low.untyped_storage().data_ptr())
            verified.append((op.table == book).all())
            if bits == 2:
                verified.append(valid_packets(op.low, shape))
    if not bool(torch.stack(verified).all()):
        raise ValueError("Unexpected sign table or noncanonical base-84 packets")


def valid_packets(words, shape):
    n, m, k = shape
    count = n * m * k // 32
    packets = words[count * 2 :].view(-1, 4)
    # Signed int32 views of [84**5, 2**32) are negative numbers close to 0.
    valid = ~((packets < 0) & (packets >= 84**5 - 2**32)).any()
    if count % 5:
        valid = valid & ((packets[-1] >= 0) & (packets[-1] < 84 ** (count % 5))).all()
    return valid


@torch.inference_mode(False)
@torch.no_grad()
def load_signed(root, profile):
    """Convert local Qwen4 BF16 directly, without sample prompts or a base cache.

    The low-bit model intentionally changes outputs relative to BF16. Use
    prepare_ before stream decoding, or save_cache before preparing it.
    """
    from .loader import _load
    from .survivor import rust_viterbi
    from .table_fit import rust_ple_fit

    bits = width(profile)
    device = torch.device("cuda", torch.cuda.current_device())
    lane_tables._ready(device)
    enc = lane_tables.Encoder(levels(profile, device), walsh=bits == 2, sign128=True)

    def pack(w):
        words = enc.encode(w)
        proj = enc.pack(words, radix84=bits == 2)
        return nested.Expert(proj, grouped=True)

    # Only the n-gram table uses trellis search. Dense projections use
    # the same hybrid mode as the independently converted comparison.
    with rust_viterbi(True), rust_ple_fit(True):
        model = _load(
            root,
            bits=bits,
            ple_bits=bits,
            group=128,
            dense="hybrid",
            compact=True,
            weighted=True,
            trellis=True,
            signed_scales=True,
            signed_pack=pack,
        )
    model._gb10_signed = profile
    validate(model, profile)
    return model
