"""Verify 47 real HF workloads, including an interrupted packed-state sequence."""

import hashlib

from check_hf_batch_delta import spec as previous
from check_hf_sparse import PrefillSuite
from hf_cli_suite import ROOT, check

KERNEL = "76ce5b479c3dfdd3db68d1b3a6b469f367b78f4c"
BENCHMARK = "4eb78da68982fd3b1017e7d1e3419b30c7d3e2bb0140cbc37b4222f89d00d08a"
COMMIT = "8d5cd42b5e41fb35607737fe3f4a7df6df57f59b"
PATCH = "a2e8d5ff1c0a08fba59414d9f6f6de0bdb6aaba2e2733f564f9b7a7800b58973"
CASES = {
    "pair_tail": [2, 19, False],
    "pair_tail_vec": [2, 19, True],
    "eight_tail": [8, 19, False],
    "eight_tail_vec": [8, 19, True],
    "eight_long": [8, 48, False],
    "eight_long_vec": [8, 48, True],
}
HASH = {
    "eight_long": "c3ffd84c909e5d913afb5f1eef4737c8fdb0bc91c438ea1be39b19b247d50374",
    "eight_long_vec": "c3ffd84c909e5d913afb5f1eef4737c8fdb0bc91c438ea1be39b19b247d50374",
    "eight_tail": "9ab51ba3322ca537594ed9c0c9bff947d581ae90401035d8e3078be253411a8f",
    "eight_tail_vec": "9ab51ba3322ca537594ed9c0c9bff947d581ae90401035d8e3078be253411a8f",
    "pair_tail": "222c32834189f12bf51cd8d1e9b77e5488dbede88ed83b032a2eb8f5a7a693f1",
    "pair_tail_vec": "222c32834189f12bf51cd8d1e9b77e5488dbede88ed83b032a2eb8f5a7a693f1",
}


class RestoreSuite(PrefillSuite):
    def header(self):
        return {**super().header(), "cli": COMMIT, "bitwise_patch": PATCH}

    def verify(self, data, git):
        patch = ROOT / "docs" / "benchmark-bitwise.diff"
        check(
            hashlib.sha256(patch.read_bytes()).hexdigest() == PATCH,
            "Changed bitwise patch",
        )
        super().verify(data, git)


def spec():
    original = previous()
    modes = dict(original.modes)
    params = dict(original.params)
    hashes = {}
    for case, (n, steps, vector) in CASES.items():
        name = original.focus + "." + case
        modes[name] = "cuda_graph"
        digest = HASH[case]
        check(hashes.setdefault((n, steps), digest) == digest, "Case inputs differ")
        params[name] = {
            "slots": n,
            "steps": steps,
            "period": 8,
            "warps": 16,
            "state_words": 524288 * n,
            "output_words": steps * 4096 * n,
            "vector": vector,
            "input_sha256": digest,
        }
    check(len(modes) == 47 and len(set(hashes.values())) == 3, "Incomplete test data")
    return RestoreSuite(
        original.package,
        original.focus,
        "state_sequences",
        original.report.with_name("hf-state-vector.json"),
        KERNEL,
        BENCHMARK,
        CASES,
        modes,
        params,
    )


if __name__ == "__main__":
    spec().main(__doc__)
