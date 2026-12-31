"""Check reversible state windows against matched HF CUDA graph workloads."""

from check_hf_state_vector import RestoreSuite
from check_hf_state_vector import spec as previous
from hf_cli_suite import check

KERNEL = "4b80b2f38c0b7222ad4b51277918b0a3523e36f1"
BENCHMARK = "f96320c7b1d524254f250d252d039097e961f9d145bdd2d68efbeaa03f813fc7"
CASES = {
    "pair_tail_bits": [2, 19],
    "eight_tail_bits": [8, 19],
    "eight_long_bits": [8, 48],
    "five_final_vec": [5, 15],
    "five_final_bits": [5, 15],
    "eight_final_vec": [8, 63],
    "eight_final_bits": [8, 63],
}
HASH = {
    "eight_final_bits": "11740e7b1244cf7b0eba70bd0eb0ce585ab53fa9d33b3b15970df3fbcdb2bf3b",
    "eight_final_vec": "11740e7b1244cf7b0eba70bd0eb0ce585ab53fa9d33b3b15970df3fbcdb2bf3b",
    "eight_long_bits": "c3ffd84c909e5d913afb5f1eef4737c8fdb0bc91c438ea1be39b19b247d50374",
    "eight_tail_bits": "9ab51ba3322ca537594ed9c0c9bff947d581ae90401035d8e3078be253411a8f",
    "five_final_bits": "fd40a89657446ec3ec9cd3acbdeaa31f3505284225cace8b3346c8c56f7505bb",
    "five_final_vec": "fd40a89657446ec3ec9cd3acbdeaa31f3505284225cace8b3346c8c56f7505bb",
    "pair_tail_bits": "222c32834189f12bf51cd8d1e9b77e5488dbede88ed83b032a2eb8f5a7a693f1",
}


def spec():
    original = previous()
    modes = dict(original.modes)
    params = dict(original.params)
    for case, (n, steps) in CASES.items():
        name = original.focus + "." + case
        modes[name] = "cuda_graph"
        params[name] = {
            "slots": n,
            "steps": steps,
            "period": 8,
            "warps": 16,
            "state_words": 524288 * n,
            "output_words": steps * 4096 * n,
            "vector": True,
            "input_sha256": HASH[case],
        }
        if case.endswith("_bits"):
            params[name]["pack_exponents"] = True
    for case in CASES:
        if case.endswith("_bits"):
            first = original.focus + "." + case
            second = first.removesuffix("_bits") + "_vec"
            check(
                params[first] == dict(params[second], pack_exponents=True),
                "Changed pair",
            )
    check(
        len(modes) == 54 and len(set(HASH.values())) == 5 and set(CASES) == set(HASH),
        "Incomplete test data",
    )
    return RestoreSuite(
        original.package,
        original.focus,
        "state_bits",
        original.report.with_name("hf-state-bits.json"),
        KERNEL,
        BENCHMARK,
        CASES,
        modes,
        params,
    )


if __name__ == "__main__":
    spec().main(__doc__)
