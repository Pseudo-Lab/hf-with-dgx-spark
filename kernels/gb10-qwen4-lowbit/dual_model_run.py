"""Compare contiguous and K-ordered packets for CUDA Rust decode on identical two-bank weights."""

import argparse
from pathlib import Path

import dual_model_check as check
import mix23_model_run as driver
import quint_kernel_run as offline
import torch


def load_banks(a, nested, inputs, d, *, keep_base=True):
    _, _, fit, control, _, _, _ = inputs
    table = control["levels"]
    d["matrices"] = []
    banks = {name: [] for name in (check.TAGS if keep_base else (check.ARM,))}
    start = driver.r.clock()
    for j, ref in enumerate(fit["rows"]):
        before = driver.r.clock()
        op, base, levels, raw, codes, row = offline.load(
            a.words, j, nested.lane_tables, ref, table[j]
        )
        if keep_base:
            banks[check.TAGS[0]].append(base)
        banks[check.ARM].append(op)
        del raw, codes, levels, base, op
        row["load_ns"] = driver.r.clock() - before
        d["matrices"].append(row)
        if j % 10 == 9:
            print("verified", j + 1, torch.cuda.memory_allocated(), flush=True)
    d["prepare_ns"] = driver.r.clock() - start
    check.conversion(d, inputs)
    return {
        k: list(zip(bank[::2], bank[1::2], strict=True)) for k, bank in banks.items()
    }


def policy(nested, inputs):
    return nested.lane_tables.quint_warps(token=tuple(inputs[3]["token_warps"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "private", "inputs", "folder", "words"):
        p.add_argument(k, type=Path)
    p.set_defaults(arm=check.ARM)
    driver.run(p.parse_args(), spec=check, load_banks=load_banks, launch_policy=policy)
