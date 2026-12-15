from .block import BlockLinear
from .dispatch import BinaryDraft

__all__ = ["BinaryDraft", "BlockLinear", "prepare_binary_draft", "prepare_block_linear"]


def prepare_binary_draft(weight, *, group: int = 256) -> BinaryDraft:
    """Pack a BF16 [vocabulary, 2048] CUDA matrix for W1A8 draft search on GB10.

    Call once before graph capture. Pass one to eight contiguous BF16 rows
    to the returned module under no_grad. Its approximate scores are for
    proposals only. Verify proposed IDs with the target model before use.
    """
    return BinaryDraft(weight, group=group)


def prepare_block_linear(weight, *, bits: int = 4) -> BlockLinear:
    """Pack a BF16 [M,2048] or [M,6144] weight for eight proposal rows.

    Use bits=4 or 8 for signed grouped weights with signed INT8 inputs.
    For DFlash2, concatenate gate and up weights before packing. Prepare
    outside CUDA graph capture and verify every proposed ID on the target.
    """
    return BlockLinear(weight, bits=bits)
