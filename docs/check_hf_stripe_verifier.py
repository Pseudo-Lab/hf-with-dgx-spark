"""Check 128-row scales and compare two GB10 expert dispatches on identical inputs."""

import argparse
import hashlib
import json
from pathlib import Path

import check_hf_focus as cli
import check_hf_signed_verifier as original
from hf_cli_suite import Suite, check

KERNEL = "c305ea2f5a3f542de8294c9ce1b2285ee7922158"
BENCHMARK = "6b40d139581ad518c10411c4bce4eca7059c8bdf15dd4632b6a796088f247c89"
REPORT = cli.REPORT.with_name("hf-stripe-verifier.json")
INPUTS = {
    "stripe84_n16_s0": {
        "inputs_sha256": "70fe8341c45fdfee11b6cf317e33a58bcd620e6db6bfe791bda645ba6c6bcdb2",
        "reference_sha256": "9c0d7433d7f0eabd846ac9411dd5ac1c49c97fe28e387b058c468c6cf110ffc6",
    },
    "stripe84_n16_s4": {
        "inputs_sha256": "85b0bc7f7553517a30ffe2d9e013004a616a9baed1d996a8eb7a8fbdd0ebb9eb",
        "reference_sha256": "21a22259c5915eeae720f16957880c7012d3e99a1560cb69b0dad2c5e969c9a8",
    },
    "stripe84_n16_s8": {
        "inputs_sha256": "631be5b75047317e9e81d092d1d4809cbb98bd0a6714de7d7fe561ec816b8700",
        "reference_sha256": "4b921faea6f60bce0af48f59eeabb29378db1dea59a2d4f57e50587629f24ce2",
    },
    "stripe84_n2_s0": {
        "inputs_sha256": "999c5f017778b8ca9d9d08e7838ae4886f53ffda30670f3b85759ae85eff41ef",
        "reference_sha256": "fddbdcdd19d67a4c25e6e1f41ee7cc7e53ceb7a4f4593ebfe90a97b0d2704e06",
    },
    "stripe84_n2_s4": {
        "inputs_sha256": "71d63268c6a29633bd68edfe2cc70860e26653d75e8ef2c22490e79dc454c1de",
        "reference_sha256": "6be9e112b409446e49ea4ddd4a74ed2f7fb68e7e78717379ab24a72e936f2d7b",
    },
    "stripe84_n2_s8": {
        "inputs_sha256": "468379037905cb6df06f6f8a9e2ceb231fecd17d749f01f8a32c86fe4c2933ec",
        "reference_sha256": "301a27317ec745ab3da89fecfd3e571981e60958e2d8a0291fca78280dd87a95",
    },
    "stripe84_n8_s0": {
        "inputs_sha256": "a220d0a0aa3e2b6a44b5f64213a70bf2c43d7e8de5bd918b536bbc08ae03724c",
        "reference_sha256": "21329658ba74775934c311aa2147bfcd66df2ef0cb95172ec642941bc86f7b06",
    },
    "stripe84_n8_s4": {
        "inputs_sha256": "402eb28bc7e7c7c3e4d5a0e670e47521a0a2e378e982dfba36f8207041ec08c9",
        "reference_sha256": "46daa7ee2415eae3dd170caa3e735eda372a1437f6d3be01eec054da56305dc8",
    },
    "stripe84_n8_s8": {
        "inputs_sha256": "e3c4db158375404d1a98d74788833fb2da244176420630356f440ba2830495f8",
        "reference_sha256": "ceccd0093dc8466c96c5f3ae97a0f43103d596299c60aca545e2a995197a3e7c",
    },
}


def metadata():
    return {**cli.metadata(), "kernel": KERNEL, "benchmark": {"lowbit": BENCHMARK}}


def scales(n):
    # The synthetic benchmark advances scales independently of the CUDA RNG.
    return bytes(
        (131 * i + 19741 + stripes) % 256
        for stripes in (8, 16)
        for i in range(8 * n * stripes)
    )


def suites():
    params = {}
    for old, item in original.suites()["lowbit"].params.items():
        if item["profile"] != "walsh84":
            continue
        name = old.replace("walsh84", "stripe84")
        key = name.removeprefix(original.FAMILY).rsplit("_", 1)[0]
        source = item["inputs_sha256"]
        data = scales(item["n"])
        digest = hashlib.sha256(data)
        new = hashlib.sha256(bytes.fromhex(source) + digest.digest()).hexdigest()
        r = INPUTS[key]
        check(
            set(r) == {"inputs_sha256", "reference_sha256"}
            and r["inputs_sha256"] == new
            and len(bytes.fromhex(r["reference_sha256"])) == 32
            and r["reference_sha256"] != item["reference_sha256"],
            "Changed scale schedule or missing scale",
        )
        params[name] = (
            item
            | r
            | {
                "source_sha256": source,
                "scale_bytes": len(data),
                "scales_sha256": digest.hexdigest(),
                "profile": "stripe84",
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
