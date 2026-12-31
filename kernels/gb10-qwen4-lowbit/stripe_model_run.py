"""Compare canonical and single-token CUDA Rust decode on identical striped weights."""

import argparse
from pathlib import Path

import mix23_model_run as driver
import stripe_kernel_run as offline
import stripe_model_check as check
import torch


def load_banks(a, nested, inputs, d):
    _, _, fit, control, _, _, _ = inputs
    table = control["levels"]
    d["matrices"] = []
    bank = []
    start = driver.r.clock()
    for j, ref in enumerate(fit["rows"]):
        before = driver.r.clock()
        op, base, levels, raw, codes, row = offline.load(
            a.words, j, nested.lane_tables, ref, table[j]
        )
        bank.append(op)
        del raw, codes, levels, base
        row["load_ns"] = driver.r.clock() - before
        d["matrices"].append(row)
        if j % 10 == 9:
            print("verified", j + 1, torch.cuda.memory_allocated(), flush=True)
    d["prepare_ns"] = driver.r.clock() - start
    check.conversion(d, inputs)
    layers = list(zip(bank[::2], bank[1::2], strict=True))
    return {k: layers for k in check.TAGS}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "private", "inputs", "folder", "words"):
        p.add_argument(k, type=Path)
    p.set_defaults(arm=check.ARM)
    driver.run(p.parse_args(), spec=check, load_banks=load_banks)
