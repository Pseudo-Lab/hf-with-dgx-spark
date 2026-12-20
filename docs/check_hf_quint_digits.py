"""Audit hot and rotating single-token projections against a common BF16 output."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median

import check_hf_dual_verifier as dual
import check_hf_focus as cli
from hf_cli_suite import Suite, check

KERNEL = "5aa8815be0d89388412197d15a84a1977196f806"
BENCHMARK = "cf85cae036d0f9867b6f8172e959a3001bbbde8f35c7bdcc95685486fdc74675"
REPORT = cli.REPORT.with_name("hf-quint-digits.json")
INPUTS = {
    "1": {
        "source_sha256": "bd84852ff66aef695afb519eb0d2cd9ca9eb5b8aed72253950d2298852d7035d",
        "reference_sha256": "e01c63949d456d04d5a2eaa78452d80a73f57cd9ba7b1897042570f97bfb0866",
    },
    "32": {
        "source_sha256": "75726ccb2ed3ae476260a14849909c166ea0126c074423b578a1ade3d2563c96",
        "reference_sha256": "f8298bf73cec0532b5fbb0700b65a4d111b94eb16cc40aec2a96f9a0fa465922",
    },
}
VARIANTS = (
    ("dual84", "token"),
    ("quint84", "token"),
    ("quint84", "digits"),
    ("quint84", "mul"),
)


def metadata():
    return {**cli.metadata(), "kernel": KERNEL, "benchmark": {"lowbit": BENCHMARK}}


def name(n, variant):
    profile, policy = variant
    return f"{profile}_n{n}_s8_{policy}"


def suites():
    params = {}
    banks = dual.bank_hash()
    check(
        set(INPUTS) == {"1", "32"}
        and len({v["reference_sha256"] for v in INPUTS.values()}) == 2
        and len({v["source_sha256"] for v in INPUTS.values()}) == 2,
        "Missing input or reference",
    )
    for n in (1, 32):
        r = INPUTS[str(n)]
        check(
            set(r) == {"source_sha256", "reference_sha256"}
            and all(len(bytes.fromhex(v)) == 32 for v in r.values()),
            "Bad data fingerprint",
        )
        scale = dual.scales(n)
        digest = hashlib.sha256(scale)
        token_hash = hashlib.sha256(
            bytes.fromhex(r["source_sha256"]) + digest.digest() + banks.digest()
        ).hexdigest()
        planes = [8 * n * m * k // 32 for m, k in ((1024, 2048), (2048, 512))]
        size = sum(m * 8 + 16 * ((m + 4) // 5) for m in planes)
        for variant in VARIANTS:
            profile, policy = variant
            params["Qwen4SignedVerifier." + name(n, variant)] = r | {
                "profile": profile,
                "n": n,
                "stride": 8,
                "jobs": 8 * n,
                "group": False,
                "token_policy": policy,
                "warps": [8, 8] if profile == "dual84" else [4, 8],
                "projection_bytes": size,
                "inputs_sha256": token_hash,
                "scale_bytes": len(scale),
                "scales_sha256": digest.hexdigest(),
                "bank_bytes": 1344,
                "banks_sha256": banks.hexdigest(),
            }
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


def verify(data, git):
    return cli.audit_rows(data, git, suites(), metadata(), 8)


def comparisons(data):
    results = {}
    for n in (1, 32):
        matrix = []
        for run in cli.RUNS:
            rows = {r["workload"]: r for r in data["rows"][run]["lowbit"]}
            samples = [rows[name(n, v)]["device_samples_ms"] for v in VARIANTS]
            matrix.append([1000 * sum(x) / (len(x) * n) for x in samples])
        baseline = [median(s) for s in zip(*matrix, strict=True)]
        summary = {}
        for i, j in ((0, 1), (1, 2), (1, 3), (2, 3)):
            ratios = [s[i] / s[j] for s in matrix]
            summary[f"{i}_to_{j}"] = {
                "speed": baseline[i] / baseline[j],
                "paired": ratios,
                "wins": sum(x > 1 for x in ratios),
            }
        results[str(n)] = {"us": baseline, "paired": summary}
    return results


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
    data = json.loads(a.output.read_text())
    verify(data, a.git)
    print(json.dumps(comparisons(data), indent=2))


if __name__ == "__main__":
    main()
