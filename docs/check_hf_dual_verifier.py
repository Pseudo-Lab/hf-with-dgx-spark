"""Compare two GB10 dispatches with the scaled split-bank dictionary."""

import argparse
import ast
import hashlib
import json
import struct
from pathlib import Path

import check_hf_focus as cli
import check_hf_signed_verifier as original
import check_hf_stripe_verifier as stripe
from hf_cli_suite import Suite, check

KERNEL = "0c0dcd493a4a6bf9a608f6079e85e2d6fd38694a"
BENCHMARK = "3e19678e3d78189d0f7587dbe68a670b2560cbe59474155ed4e6a00cc56d185b"
REPORT = cli.REPORT.with_name("hf-dual-verifier.json")
INPUTS = {
    "dual84_n16_s0": {
        "inputs_sha256": "5ccf3760d41af825a780b9c5589dcfa991d5dca318790ced1f39e3adb0fb9a02",
        "reference_sha256": "b60e6b601c9f54ebd73e0fe51d5e0d98b21493c32c609f44f0c79fc83d093b29",
    },
    "dual84_n16_s4": {
        "inputs_sha256": "2d3f48f1c5e3d8e60bbb57e98b3f14e71caa7f71deaab284b15c46d73971bc04",
        "reference_sha256": "a04869febb2a21b517c1fbb311f4eab51ed751f6f01c9fadfd22e39d2172f497",
    },
    "dual84_n16_s8": {
        "inputs_sha256": "f4a8ca2b793dcecc41c9508b4635299eca84729a170e6899796df37d336b1cec",
        "reference_sha256": "5999cb0366866a1f2773488313b987a98ca66f15853f1e0a49b4ddc78fa0f407",
    },
    "dual84_n2_s0": {
        "inputs_sha256": "e979d793898bdb5c25691f94e949a551603ca0387e5fa505abfb11f943d11fad",
        "reference_sha256": "9be249d144847ff2f99c3ecf47ed04b632aa3d5db4704f19cb04bc6a06024c52",
    },
    "dual84_n2_s4": {
        "inputs_sha256": "c7a83d84b54231dac0b0d34902dab6b6cf9be9147f678243bf7a69dbf21369e6",
        "reference_sha256": "aee67c40e69724026c03068a59c7e8122214ffcf05cfc340cac830fc937c12bb",
    },
    "dual84_n2_s8": {
        "inputs_sha256": "1877270b12fd80e52ffc7bc81176b23594f2bc634229b6750fcf59baeb5e5c09",
        "reference_sha256": "96ee62da6ca5613692c52dd795111dc0f7a152e19199be4312933371adc4abfd",
    },
    "dual84_n8_s0": {
        "inputs_sha256": "208c71581e603cc07fb0a5f68b2ad6e535374846279d5595d8b869a4c3e04506",
        "reference_sha256": "3d674d757f793118316afec64539b43619c2bd7e68e49fc50cf7e8b872f25023",
    },
    "dual84_n8_s4": {
        "inputs_sha256": "ba0be7f5391a883c5eeb3fe1a80d3d2cb6f5c51355c7ee2c14d35f431a650d0a",
        "reference_sha256": "953535413afd7cb853f62e1e5ae2c5866e6f890c7ce67c6802bf0f108dd55c3a",
    },
    "dual84_n8_s8": {
        "inputs_sha256": "b31371f183d14a594f2eddcf88df6c4722d7d3fe744d408e9e406342e609a0eb",
        "reference_sha256": "8ba562b1de3af2fecbb2aac1cd0dc0ea2ebd8b30d688445f70ce5d74092f0452",
    },
}


def metadata():
    return {**cli.metadata(), "kernel": KERNEL, "benchmark": {"lowbit": BENCHMARK}}


scales = stripe.scales


def bank_hash():
    # Read constants only. The offline verifier needs neither torch nor CUDA.
    p = (
        Path(__file__).resolve().parents[1]
        / "kernels/gb10-qwen4-lowbit/torch-ext/gb10_qwen4_lowbit/signed_levels.py"
    )
    (values,) = [
        ast.literal_eval(node.value)
        for node in ast.parse(p.read_text()).body
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "WALSH84" for t in node.targets)
    ]
    check(len(values) == 42 and all(len(v) == 4 for v in values), "Bad bank shape")
    data = b"".join(
        struct.pack("<8H", *v, *w)
        for v, w in zip(values, values[1:] + values[:1], strict=True)
    )
    digest = hashlib.sha256(data)
    check(
        digest.hexdigest()
        == "2dc68ec181ecd80c4c84b0c585e4d482dd6fb63c1313336bc622176e807ad183",
        "Changed bank order",
    )
    return digest


def suites():
    params = {}
    banks = bank_hash()
    for old, item in original.suites()["lowbit"].params.items():
        if item["profile"] != "walsh84":
            continue
        name = old.replace("walsh84", "dual84")
        key = name.removeprefix(original.FAMILY).rsplit("_", 1)[0]
        source = item["inputs_sha256"]
        data = scales(item["n"])
        digest = hashlib.sha256(data)
        new = hashlib.sha256(
            bytes.fromhex(source) + digest.digest() + banks.digest()
        ).hexdigest()
        r = INPUTS[key]
        check(
            set(r) == {"inputs_sha256", "reference_sha256"}
            and r["inputs_sha256"] == new
            and len(bytes.fromhex(r["reference_sha256"])) == 32
            and r["reference_sha256"]
            not in (
                item["reference_sha256"],
                stripe.INPUTS[key.replace("dual84", "stripe84")]["reference_sha256"],
            ),
            "Changed scale schedule or missing scale",
        )
        params[name] = (
            item
            | r
            | {
                "source_sha256": source,
                "scale_bytes": len(data),
                "scales_sha256": digest.hexdigest(),
                "profile": "dual84",
                "bank_bytes": 1344,
                "banks_sha256": banks.hexdigest(),
            }
        )
    check(
        len(INPUTS) == 9
        and len(params) == 18
        and len({r["reference_sha256"] for r in INPUTS.values()}) == 9,
        "Expected nine distinct reference outputs",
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


def verify(data, git):
    return cli.audit_rows(data, git, suites(), metadata(), 18)


def comparisons(data):
    return original.comparisons(data, inputs=INPUTS)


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
