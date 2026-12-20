"""Verify 189 HF workloads and the two physical stores for each signed grid."""

from check_hf_interleaved import spec as previous
from check_hf_signed_panel import SignedSuite
from hf_cli_suite import check

KERNEL = "548dc5cd164f1f3b3fdee7dc94fc52ad548da96b"
BENCHMARK = "fe05b1b851ae296c4a74ec307645e0acc3fd53346039ba05edc63877ee2a3bd3"
HASH = {
    "down2": "d1a51872435925269a87755ea68bb37f8f7e9a85f3d6b8dabfc7cb1445e0f1ea",
    "down3": "88076536aebe37dbeed8093aa3ee204ac8769b932cbe61b5df18122bf6f5848d",
    "up2": "a04a6d5250eb7643f0f17c165379ce8091c998deffab500ae363db853790ddb1",
    "up3": "292d9c9d27c2b305e5b178631ac7bec69419a9a00415bbc77c3a511e91fc35cd",
}
CASES = {
    kind + str(b) + ("_wide" if padded else ""): [kind, b, padded]
    for kind in ("up", "down")
    for b in (2, 3)
    for padded in (False, True)
}


def spec():
    original = previous()
    modes = dict(original.modes)
    params = dict(original.params)
    check(
        set(HASH) == {kind + str(b) for kind, b, _ in CASES.values()}
        and len(set(HASH.values())) == 4,
        "Missing paired fixtures",
    )
    for label, (kind, b, padded) in CASES.items():
        name = "AdaptiveLaneExperts." + label
        modes[name] = "cuda_graph"
        count = 32 * 2048 * (1024 if kind == "up" else 512)
        params[name] = {
            "positions": 4,
            "experts": 32,
            "bits": b,
            "padded": padded,
            "up": kind == "up",
            "bytes": count * (8 if padded else 2 * b + 1) // 16 + 256,
            "input_sha256": HASH[kind + str(b)],
        }
    check(len(modes) == 189, "Expected the full HF suite")
    return SignedSuite(
        original.package,
        "AdaptiveLaneExperts",
        "stores",
        original.report.with_name("hf-lane-experts.json"),
        KERNEL,
        BENCHMARK,
        CASES,
        modes,
        params,
    )


if __name__ == "__main__":
    spec().main(__doc__)
