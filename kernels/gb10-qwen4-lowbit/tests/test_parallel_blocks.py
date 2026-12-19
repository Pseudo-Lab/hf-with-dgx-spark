"""
All fixtures exercise shape and mode guards before loading a checkpoint.
"""

import pytest


@pytest.mark.parametrize(
    "kwargs",
    [
        {"rust": object()},
        {"binary": 1},
        {"binary": True},
        {"block_bits": 8},
        {"block_bits": True, "rust": object()},
        {"block_bits": 4.0, "rust": object()},
        {"block_bits": 5, "rust": object()},
        {"depth": 0, "rust": object(), "block_bits": 4},
        {"depth": 3, "adaptive": True, "rust": object(), "binary": True},
    ],
)
def test_reject(kernel, kwargs):
    with pytest.raises(ValueError):
        kernel.load_dflash(None, None, **kwargs)
