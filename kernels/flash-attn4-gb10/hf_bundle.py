"""Load the exact Hub implementation used for the GB10 measurements."""
import hashlib
import importlib
from pathlib import Path

HF_SNAPSHOT = "58c4304249110a304016ad2507259f9e63a3e752"
INTERFACE_SHA256 = "5926ab3c6c9b134c2f1f72bab589c6ae576bff3d80ed34288c171dec3cfb8967"


def load_hf():
    from kernels import get_kernel

    stock = get_kernel("kernels-community/flash-attn4", revision=HF_SNAPSHOT)
    interface = importlib.import_module(stock.flash_attn_func.__module__)
    path = Path(interface.__file__)
    if hashlib.sha256(path.read_bytes()).hexdigest() != INTERFACE_SHA256:
        raise RuntimeError(f"Unexpected HF interface: {path}")
    return stock
