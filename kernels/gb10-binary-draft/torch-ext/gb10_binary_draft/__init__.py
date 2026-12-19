from .block import BlockLinear
from .dispatch import BinaryDraft
from .vector import DraftVector

__all__ = [
    "BinaryDraft",
    "BlockLinear",
    "DraftVector",
    "prepare_binary_draft",
    "prepare_block_linear",
    "prepare_mtp_projection",
]


def prepare_binary_draft(
    weight, *, group: int = 256, single_row: bool = False
) -> BinaryDraft:
    """Pack a BF16 [vocabulary, 2048] CUDA matrix for W1A8 draft search on GB10.

    Call once before graph capture. Pass one to eight contiguous BF16 rows
    to the returned module under no_grad. Its approximate scores are for
    proposals only. Verify proposed IDs with the target model before use.
    Use single_row=True for a group-256 Qwen4 MTP head with a single input.
    Its select128 method matches unsorted indices on the pinned torch build.
    """
    return BinaryDraft(weight, group=group, single_row=single_row)


def prepare_block_linear(weight, *, bits: int = 4) -> BlockLinear:
    """Pack a BF16 [M,K] weight (K=2048, 4096 or 6144) for eight proposal rows.

    Use bits=4 or 8 for signed grouped weights with signed INT8 inputs.
    For DFlash2, concatenate gate and up weights before packing. Prepare
    outside CUDA graph capture and verify every proposed ID on the target.
    """
    return BlockLinear(weight, bits=bits)


def prepare_mtp_projection(weight, *, bits: int = 4) -> DraftVector:
    """Pack a single-position Qwen4 proposal projection on GB10.

    Use the BF16 Q, output or stacked routed MTP expert weights. Supply
    one activation for Q, output and gate/up, or eight for down. Routed
    projections need eight int64 expert IDs. For Q and O only, project_batch
    accepts four or eight independent rows. Verify proposals on the target.
    """
    return DraftVector(weight, bits=bits)
