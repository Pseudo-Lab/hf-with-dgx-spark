"""Require 36 prior tasks and five complete, exact batched recurrent updates."""

from check_hf_restore import spec as previous
from check_hf_sparse import PrefillSuite
from hf_cli_suite import ROOT, check

OUTPUT = ROOT / "reports/qwen4-gb10/gb10-01/hf-batch-delta.json"
KERNEL = "ac4869f4cf699ddfc7a6599513c6316ebb0787d6"
BENCHMARK = "cd4e7b35912a89f13bebbc353d01e3ac9e09cf2c6bffae1575b61b740e616322"
CASES = {
    "pair_full": [2, 1],
    "pair_four": [2, 4],
    "eight_full": [8, 1],
    "eight_two": [8, 2],
    "eight_four": [8, 4],
}
# Same BF16 inputs, initial FP32 state and FP32 decay lookup in each comparison.
HASH = {
    2: "5c2da45272bca80582ab0696869ea8964d0aa73776b3118ceaab14ed283e6a09",
    8: "b242d2903736240665399954a02c10275f169da68aeaf3881df2bfe69f67b047",
}


def spec():
    original = previous()
    modes = dict(original.modes)
    params = dict(original.params)
    focus = "Qwen4BatchDelta"
    for case, (slots, period) in CASES.items():
        name = focus + "." + case
        modes[name] = "cuda_graph"
        params[name] = {
            "slots": slots,
            "steps": 4,
            "period": period,
            "warps": 8,
            "state_words": slots * 32 * 128 * 128,
            "output_words": slots * 32 * 128 * 4,
            "input_sha256": HASH[slots],
        }
    check(len(modes) == 41, "Missing or repeated workload")
    return PrefillSuite(
        original.package,
        focus,
        "slots_and_period",
        OUTPUT,
        KERNEL,
        BENCHMARK,
        CASES,
        modes,
        params,
    )


if __name__ == "__main__":
    spec().main(__doc__)
