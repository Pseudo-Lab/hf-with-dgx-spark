"""Match all 24 W3 CLI rows against the same layer-17 routing histograms."""

import argparse
import ast
import hashlib
import json
import subprocess
from pathlib import Path
from statistics import median

import check_hf_focus as cli
from hf_cli_suite import ROOT, Suite, check

KERNEL = "fe22c2fef4e1b185893ee2584480d2c301a1a389"
BENCHMARK = "0ae467c66ebc0df3e3d6888002818bede3a883fe699dcab908bf0cee4b0352d6"
REPORT = cli.REPORT.with_name("hf-prompt-tiles.json")
FAMILY = "W3PromptTiles."
CASES = ("short", "mid", "long", "all", "p512", "p128")
INPUTS = {
    "down_all": [
        16384,
        188,
        "612500e20295b54d87a454c410781cb8f19031286758a4a411c3d5300173e16a",
    ],
    "down_long": [
        15174,
        66,
        "12f06d5e42b787d1b04e6b3266c5be8af1307a776a19b09b0c454578d656b730",
    ],
    "down_mid": [
        638,
        28,
        "710b2394511126bb0caff0938650c750916d9e59c4e43c7d0ac75815282ad224",
    ],
    "down_p128": [
        1024,
        95,
        "e9b3485aceb07abce285b2488716063dea1cd374391d2818eaaf9988e965bdfc",
    ],
    "down_p512": [
        4096,
        146,
        "2bddbcf0fa98adbdec66ccc3a177988e8e6e9ce859d59213fcc9d74a02f90e1b",
    ],
    "down_short": [
        554,
        76,
        "8264dffb88071854169cbd5c07438bb9450c8fc205fd7b31946d9adc9b754bc7",
    ],
    "up_all": [
        16384,
        188,
        "9097a4ebe5d382d2da36081af85dc1583a783e3d3364f7995b564cd10ade9f53",
    ],
    "up_long": [
        13584,
        36,
        "7fee4ea165764dd159631f6f93c286e51b559002d9ed645e4ddd2a6276e56178",
    ],
    "up_mid": [
        2228,
        58,
        "6d7d9d10df8894dd5a40de9043be8e9e7db410715e8c8e61d29d51faa01eea4f",
    ],
    "up_p128": [
        1024,
        95,
        "e23d1c3b49ea6ba06091ca65c9852b005d020a8d1d21bbd91dfc7ad68ceba27c",
    ],
    "up_p512": [
        4096,
        146,
        "54a738f863a6a07d68270d7fb66c3dc21844b248d0b205837ea62987aaef7d5e",
    ],
    "up_short": [
        554,
        76,
        "219f7a0816b4005aa31a12e22d6b990c95e538cc1d07eb2363f49dec90a81f33",
    ],
}
COUNTS = {
    "2048": "be3f537e6ab1866517f02c13736ee316b7cf2bd9b734cfbce4112a30241b63f9",
    "512": "d68d772877bdfbcf80bf3375bb5cdf84ff98a10f857a2c802ff609f4f803da78",
    "128": "9ee6e1d0465990f68a8a16786dbae54217af50b781c55cf6a6dea5ada696a3f5",
}


def metadata():
    return {**cli.metadata(), "kernel": KERNEL, "benchmark": {"lowbit": BENCHMARK}}


def suites():
    params = {}
    for part in ("up", "down"):
        for case in CASES:
            key = f"{part}_{case}"
            rows, experts, digest = INPUTS[key]
            tokens = {"p128": 128, "p512": 512}.get(case, 2048)
            check(
                0 < rows <= 8 * tokens
                and 0 < experts <= 256
                and len(digest) == 64
                and bytes.fromhex(digest).hex() == digest,
                "Invalid fixture",
            )
            if case in ("all", "p128", "p512"):
                check(rows == 8 * tokens, "Missing routes")
            for staged in (False, True):
                name = FAMILY + key + ("_staged" if staged else "")
                params[name] = {
                    "layer": 17,
                    "projection": part,
                    "tokens": tokens,
                    "case": case,
                    "staged": staged,
                    "rows": rows,
                    "experts": experts,
                    "input_sha256": digest,
                }
    check(
        len(INPUTS) == len({v[2] for v in INPUTS.values()}) == 12, "Overlapping inputs"
    )
    return {
        "lowbit": Suite(
            "gb10-qwen4-lowbit",
            "",
            "",
            REPORT,
            KERNEL,
            BENCHMARK,
            {},
            dict.fromkeys(params, "cuda_graph"),
            params,
        )
    }


def check_counts():
    src = subprocess.check_output(
        ["git", "show", KERNEL + ":kernels/gb10-qwen4-lowbit/benchmarks/benchmark.py"],
        cwd=ROOT,
    )
    (cls,) = [
        o
        for o in ast.parse(src).body
        if isinstance(o, ast.ClassDef) and o.name == "W3PromptTiles"
    ]
    (node,) = [
        o
        for o in cls.body
        if isinstance(o, ast.AnnAssign) and o.target.id == "_histograms"
    ]
    hist = ast.literal_eval(node.value)
    check(hist.keys() == {128, 512, 2048}, "Missing input lengths")
    for n, payload in hist.items():
        raw = bytes.fromhex(payload)
        check(
            len(raw) == 512 and hashlib.sha256(raw).hexdigest() == COUNTS[str(n)],
            "Wrong routing histogram",
        )
        values = [int.from_bytes(raw[i : i + 2], "little") for i in range(0, 512, 2)]
        check(sum(values) == n * 8 and max(values) <= n, "Inconsistent routing counts")
        for side, hi in (("up", 80), ("down", 32)):
            intervals = (
                {"all": (1, n), "short": (2, 16), "mid": (17, hi), "long": (hi + 1, n)}
                if n == 2048
                else {"p" + str(n): (1, n)}
            )
            for case, (lower, upper) in intervals.items():
                kept = [z for z in values if lower <= z <= upper]
                check(
                    INPUTS[side + "_" + case][:2] == [sum(kept), len(kept)],
                    "Different job classes",
                )


def verify(data, git):
    if git:
        check_counts()
    return cli.audit_rows(data, git, suites(), metadata(), 24)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--capture", type=Path)
    p.add_argument("--output", type=Path, default=REPORT)
    p.add_argument("--git", action="store_true")
    a = p.parse_args()
    if a.capture:
        data = cli.gather(a.capture, suites(), metadata())
        verify(data, a.git)
        a.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    times = verify(json.loads(a.output.read_text()), a.git)
    for root in INPUTS:
        left, right = (times[FAMILY + root + suffix] for suffix in ("", "_staged"))
        print(
            root,
            round(median(left), 3),
            round(median(right), 3),
            [round(x / y, 4) for x, y in zip(left, right, strict=True)],
        )


if __name__ == "__main__":
    main()
