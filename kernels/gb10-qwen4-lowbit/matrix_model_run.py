"""Run the 84-symbol matrix-specific grid through the original three CUDA Rust layouts."""

import argparse
from pathlib import Path

import matrix_model_check as check
import mix23_model_run

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "private", "inputs", "folder"):
        p.add_argument(k, type=Path)
    p.set_defaults(arm=check.ARM)
    mix23_model_run.run(p.parse_args(), spec=check, per_matrix=True)
