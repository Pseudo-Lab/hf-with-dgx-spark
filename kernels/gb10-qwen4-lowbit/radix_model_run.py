"""Compare 84-symbol Qwen4 weights in padded, seven-bit and five-digit layouts."""

import argparse
from pathlib import Path

import mix23_model_run
import radix_model_check

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "private", "inputs", "folder"):
        p.add_argument(name, type=Path)
    p.add_argument("--arm", choices=radix_model_check.ARMS, required=True)
    mix23_model_run.run(p.parse_args(), spec=radix_model_check)
