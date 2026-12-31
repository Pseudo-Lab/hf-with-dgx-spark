"""Verify 151 HF workloads, including 12 CUDA Rust signed attention cases."""

import hashlib

from check_hf_prefix import spec as previous
from check_hf_sparse import PrefillSuite
from hf_cli_suite import ROOT, check

KERNEL = "e25717f666d0ffddd41779bafe101712a6308b40"
BENCHMARK = "446ff0b4b547869d27d0d4df2ccd12dc8363dab3b699021876120bdb41a1d88a"
COMMIT = "8d5cd42b5e41fb35607737fe3f4a7df6df57f59b"
PATCH = "a2e8d5ff1c0a08fba59414d9f6f6de0bdb6aaba2e2733f564f9b7a7800b58973"
CASES = {
    f"{kind}{n}" + ("_paired" if paired else ""): [kind, n, paired]
    for kind in ("joint", "query", "output")
    for n in (29, 32)
    for paired in (False, True)
}
HASH = {
    "joint29": "3de87876001ef769f0b561690685110b83ca4c353fd3f8ea0e0117eca0afb903",
    "joint32": "7b1a8d01eee71ee65046dfb7f77f675bac9d024f513b128aa911a29d930aee40",
    "output29": "895f624e101bc3f776652098c214afce7daf16502f6fe689e83993dbbbfe0734",
    "output32": "c2bb3883f8cf7d0fe056916bd49a7c7683237aca3e7c610365e034ae4b54972a",
    "query29": "694f04785222483ebcdbe8c152349500307a906f01ee3adfa1c57309c678a2d1",
    "query32": "ba7673f59756d194f4a2aaed4c2074abea9c47a58f2e7fb9eef4e2672da6d67d",
}


class SignedSuite(PrefillSuite):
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
    check(
        set(HASH) == {kind + str(n) for kind, n, _ in CASES.values()}
        and len(set(HASH.values())) == 6,
        "Incomplete fixtures",
    )
    for label, (kind, n, paired) in CASES.items():
        name = "SignedAttention." + label
        modes[name] = "cuda_graph"
        k, m = {"joint": (2048, 12288), "query": (2048, 8192), "output": (4096, 2048)}[
            kind
        ]
        params[name] = {
            "rows": n,
            "columns": k,
            "outputs": m,
            "paired": paired,
            "input_sha256": HASH[kind + str(n)],
        }
    check(len(modes) == 151, "Expected all signed projections")
    return SignedSuite(
        original.package,
        "SignedAttention",
        "panels",
        original.report.with_name("hf-signed-panel.json"),
        KERNEL,
        BENCHMARK,
        CASES,
        modes,
        params,
    )


if __name__ == "__main__":
    spec().main(__doc__)
