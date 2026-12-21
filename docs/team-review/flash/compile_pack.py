"""Compile the first failing HF call with FakeTensorMode. No kernel launch."""

import argparse
import os
import sys
from pathlib import Path

import flash_plan as p
import pack_repeat as r


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pr-directory", required=True, type=Path)
    parser.add_argument(
        "--arm", choices=("probe", "unpacked", "ported"), default="probe"
    )
    args = parser.parse_args()
    root = args.pr_directory.resolve()
    case = r.h.select(root)[1]
    p.require(
        case["id"] == "09f15dc2dfe34363"
        and case["dtype"] == "bf16"
        and case["mask"] == "causal",
        "Wrong compiler control",
    )
    os.environ.update(
        CUDA_VISIBLE_DEVICES="",
        FLASH_ATTENTION_ARCH="sm_121",
        CUTE_DSL_ARCH="sm_121a",
        FLASH_ATTENTION_NUM_SMS="48",
        FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED="0",
    )
    import torch
    from torch._subclasses.fake_tensor import FakeTensorMode

    p.require(not torch.cuda.is_available(), "Expected hidden GPU")
    sys.path.insert(0, str(root))
    import sweep

    p.require(Path(sweep.__file__).resolve() == root / "sweep.py", "Wrong import")
    raw, timed, provenance = sweep.setup_methods("eager")
    p.require(
        {k: v["sha256"] for k, v in provenance.items()} == p.INTERFACES,
        "Changed interface",
    )
    with (
        r.implementation(sweep.load_hf(), args.arm) as api,
        torch.inference_mode(),
        FakeTensorMode(),
    ):
        p.require(
            api.is_fake_mode() and api._get_device_arch() == 121, "Unexpected dispatch"
        )
        if args.arm == "unpacked":
            raw, _ = r.unpacked(api, raw, timed)
        b, m, n, h, g, d, dv = case["shape"]

        def make(*shape):
            return torch.empty(*shape, device="cuda:0", dtype=torch.bfloat16)

        q, k, v = make(b, m, h, d), make(b, n, g, d), make(b, n, g, dv)
        try:
            y, lse = raw["hf_stock"](q, k, v, True, True)
        except Exception as exc:
            if args.arm != "probe" or not r.rejected(exc):
                raise
            print(case["id"], "reproduced cute.copy IR error: ((8),(1)) vs (1,(1))")
        else:
            p.require(args.arm != "probe", "Original unexpectedly compiled")
            p.require(
                y.shape == q.shape and lse.shape == (b, h, m), "Wrong fake metadata"
            )
            print(case["id"], args.arm, "compiled only")
    p.require(not torch.cuda.is_available(), "GPU must stay hidden")


if __name__ == "__main__":
    main()
