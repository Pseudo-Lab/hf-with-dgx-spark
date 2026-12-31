"""Check every live DeltaNet output and state shape with identical CLI inputs."""

from check_hf_group_qsa import spec as previous
from check_hf_state_bits import RestoreSuite
from hf_cli_suite import check

KERNEL = "664953980045808ef5a7c3a58e61c386f04e99db"
BENCHMARK = "ece95d15bc2fe3889f3e7f50003007ef181e9c8664543b15a9de9d5040aceff2"
CASES = {
    "one8": [8, 64, 375, 5730304],
    "two8": [8, 128, 775, 7368704],
    "one16": [16, 64, 859, 11907072],
    "two16": [16, 128, 1374, 14016512],
}
HASH = {
    "one16": "3151739efce4a08b8f8e80582f3cc95e3687c7300b98f07d83d83dbd9a2a1829",
    "one8": "346ebcf4c11de73956f870a037cdd976da1bf127d944634a6ab2e8573e1da22f",
    "two16": "fa567689b7cc087402570aaa184a1af4274a66c62fe7f36e89258b82c533ab8e",
    "two8": "e6516ed59d39fa9749efe0f64202d25ec86e754da8572f566c4c8b9a3d242ef6",
}


def spec():
    orig = previous()
    focus = "Qwen4ShortDelta"
    modes = dict(orig.modes)
    params = dict(orig.params)
    for case, (rows, width, total, words) in CASES.items():
        name = focus + "." + case
        modes[name] = "cuda_graph"
        digest = HASH[case]
        check(
            len(digest) == 64
            and int(digest, 16) > 0
            and words == total * 4096 + rows * 32 * 128 * 128,
            "Invalid DeltaNet fixture",
        )
        params[name] = {
            "rows": rows,
            "width": width,
            "tokens": total,
            "output_words": words,
            "input_sha256": digest,
        }
    check(
        len(modes) == 73 and set(CASES) == set(HASH) and len(set(HASH.values())) == 4,
        "Incomplete short workloads",
    )
    return RestoreSuite(
        orig.package,
        focus,
        "short_delta",
        orig.report.with_name("hf-short-delta.json"),
        KERNEL,
        BENCHMARK,
        CASES,
        modes,
        params,
    )


if __name__ == "__main__":
    spec().main(__doc__)
