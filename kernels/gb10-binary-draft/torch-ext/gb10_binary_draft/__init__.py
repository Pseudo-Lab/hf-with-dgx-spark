from .dispatch import BinaryDraft

__all__ = ["BinaryDraft", "prepare_binary_draft"]


def prepare_binary_draft(weight, *, group: int = 256) -> BinaryDraft:
    """Pack a BF16 [vocabulary, 2048] CUDA matrix for W1A8 draft search on GB10.

    Call once before graph capture. Pass one to eight contiguous BF16 rows
    to the returned module under no_grad. Its approximate scores are for
    proposals only. Verify proposed IDs with the target model before use.
    """
    return BinaryDraft(weight, group=group)
