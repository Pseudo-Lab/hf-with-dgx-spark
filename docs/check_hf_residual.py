"""Validate all 83 Qwen4 low-bit workloads including both BF16 residual outputs."""

import json

from check_hf_embeddings import parameters, verify_modes
from hf_cli_suite import ROOT, Suite

REPORT = ROOT / "reports/qwen4-gb10/gb10-01/hf-residual.json"
KERNEL = "84e92d7dac8e70c05356728bcf184c0d64ce24fd"
BENCHMARK = "2a64fa1f3dec8cdc4f146bdab81ccb8e23eecf02563b420aa346c021f7b31a86"
LENGTHS = {"prompt": 256, "partial": 1025, "long": 8192}


def spec():
    modes = json.loads(REPORT.with_name("hf-embeddings.json").read_text())["modes"]
    verify_modes(modes)
    params = parameters()
    for name, length in LENGTHS.items():
        key = "InjectAndNormalize." + name
        modes[key] = "cuda_graph"
        params[key] = {"tokens": length, "groups": 4, "width": 2048}
    return Suite(
        "gb10-qwen4-lowbit",
        "InjectAndNormalize",
        "residual_tokens",
        REPORT,
        KERNEL,
        BENCHMARK,
        LENGTHS,
        modes,
        params,
    )


if __name__ == "__main__":
    spec().main(__doc__)
