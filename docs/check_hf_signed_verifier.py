"""Compare direct and eight-slot verifier kernels at controlled expert overlap."""

import argparse
import json
from pathlib import Path
from statistics import median

import check_hf_focus as cli
from hf_cli_suite import Suite, check

KERNEL = "224ac9add723f298bc13c59afe83866d692cbbf2"
BENCHMARK = "95140f49c027e24a9b519f659369e5989fcd6dac06758b76a8f112d8bad33b8c"
REPORT = cli.REPORT.with_name("hf-signed-verifier.json")
FAMILY = "Qwen4SignedVerifier."
INPUTS = {
    "sign31_n16_s0": {
        "inputs_sha256": "0c05857a73e038d53d9337b222ec070b925411496d22f16ed1db3bdaa0f7b900",
        "reference_sha256": "1f387991af5d89a30b502d737801a128e509091235f41cddcbb2ecd74e50bd70",
    },
    "sign31_n16_s4": {
        "inputs_sha256": "ffd5587fe954356c07dde37bbd8b4d43865a710a8c52e041f001b852ba80189e",
        "reference_sha256": "21c64ba2a8a64d00a68e0e59f816a104fb57a8a52fac0d793dcb216bd449e418",
    },
    "sign31_n16_s8": {
        "inputs_sha256": "0a4b0c23482777c59a942c2545b39d911c84a44dcddb07bd0cba6f5e400d6214",
        "reference_sha256": "63fa4275f775cc29312268d340860b1874c671d0b65137cc79e5a818eea83fcd",
    },
    "sign31_n2_s0": {
        "inputs_sha256": "3902088e1c9a75d328d64e7c77f7f2af8de625c436efe1fab219298904f2e55b",
        "reference_sha256": "f7e68f37863cdf5ea13fc541f09f063d13233e9ebfc634572b0c76ed0486bc38",
    },
    "sign31_n2_s4": {
        "inputs_sha256": "7b81ed445d3e01135d3f9f7e1cb669d53eb9005beab66a3bbeb13fbcd5acf8fe",
        "reference_sha256": "b5f80824c06c0afb2285b858dceb9d3cb4179079b7a74a060a6b4a053fbd8066",
    },
    "sign31_n2_s8": {
        "inputs_sha256": "f36e198852a8528deba77104ff4761ce1cc694d7cb720a70bfaf09be0c1bb26f",
        "reference_sha256": "ad35ec3088568dda66499552b2664bbedbd7432edfe85d6940e9396fa5bf4f4c",
    },
    "sign31_n8_s0": {
        "inputs_sha256": "7a97467d2645060b4a3279f2f3c99325f8c1fe00f08d9b5fde92cf18405117e4",
        "reference_sha256": "4500399f38b286d901557dc0f2a07dfe8a392c23732aacc19c2d3b9751382bac",
    },
    "sign31_n8_s4": {
        "inputs_sha256": "bbec065f501e369b83944491db9624db1843742793d6e9d2f1265e755ea12923",
        "reference_sha256": "5c6962be7cd6e778d9116d9fee6ceac59d26d52a5f32bda86cd84f4bc1508e76",
    },
    "sign31_n8_s8": {
        "inputs_sha256": "1b60d8b599402ee826179be3105d63c7e8850642df09ab023e7044ae77d7af41",
        "reference_sha256": "0bb304e54a11aed3c2005f93193794c164266b0e027f5e25020336cb3c19f2d9",
    },
    "walsh84_n16_s0": {
        "inputs_sha256": "a9577739f3a004c7567074022b4bd511c329518a6dd77ac94920143969939f47",
        "reference_sha256": "1e767d1776b86798c80cd4882c40f30ce05be18c5ab5175700b202cca487b4cc",
    },
    "walsh84_n16_s4": {
        "inputs_sha256": "ed6cd963dabf89d20df1cf8aa71e0795cece95105e77542b1fb20301eb71d2b5",
        "reference_sha256": "70688a7f073e01482ccadcd45f10cfaeab4372345280efd103b2c4002d2b9a96",
    },
    "walsh84_n16_s8": {
        "inputs_sha256": "4c6509f6ad673fc5e9f1efbfdca1532b12e4a9a4c68cee7969f44605393edbea",
        "reference_sha256": "698817f8883ab6b15fce784a38b6d3908b7aef50fb20dfbe062dd83e5bd0d53f",
    },
    "walsh84_n2_s0": {
        "inputs_sha256": "e8991e0b23f375a2454923fb52c7a5597350d99aa7a2eb56de6806c750f7c5d3",
        "reference_sha256": "4dc4d2b90c235171ce45458c80c166a7f40db25204d16492611bf7d2dee9c0ac",
    },
    "walsh84_n2_s4": {
        "inputs_sha256": "845ca77f201e9aa951701e5ac3ccef1bf1e3893d65145ba3a80018508d297673",
        "reference_sha256": "42e55622f6c6cda6a9543e6f31435390d444f9000541204d57d82dd7a38345f9",
    },
    "walsh84_n2_s8": {
        "inputs_sha256": "2bf5a469047cd92dc9aaa981f5626199e29f37004b40fc15714b03cc1dcbdb54",
        "reference_sha256": "4e4b0059f8aa0d501a3341228ba62f617e7476b67c46523758f6e3d8d766a3f7",
    },
    "walsh84_n8_s0": {
        "inputs_sha256": "6df1960a35d28143c32fb606e1e94689ff6a639e1bb61f4d99a9c1978b48f014",
        "reference_sha256": "20af4cf447fe3baeec431abf5212c6087c9ade50e9007e13106e14fb490c4121",
    },
    "walsh84_n8_s4": {
        "inputs_sha256": "8a1458e1e9f041d42a07132f52d1c07111cfd1a347194ea6990883ae13567ab4",
        "reference_sha256": "a20bbad04e3172b3ac591cba9631e1f5508cd399056c190ac5879203a75f6392",
    },
    "walsh84_n8_s8": {
        "inputs_sha256": "01a59bebaec76baedfccc2f261c1673f8a763449b38d8788b912c4d01fed3345",
        "reference_sha256": "c08e2a7905f7243ebac11db97b7d3db75b57416b55c706badd626e6123db9db0",
    },
}
POLICIES = ("separate", "group")


def metadata():
    return {**cli.metadata(), "kernel": KERNEL, "benchmark": {"lowbit": BENCHMARK}}


def suites():
    params = {}
    for profile in ("sign31", "walsh84"):
        for width in (2, 8, 16):
            count = 8 * width
            size = 0
            for m, k in ((1024, 2048), (2048, 512)):
                planes = count * m * k // 32
                size += (
                    planes * 31 // 2
                    if profile == "sign31"
                    else planes * 8 + 16 * ((planes + 4) // 5)
                )
            for stride in (0, 4, 8):
                key = f"{profile}_n{width}_s{stride}"
                jobs = 8 + stride * (width - 1) if stride else 8 * ((width + 7) // 8)
                hashes = INPUTS[key]
                check(
                    set(hashes) == {"inputs_sha256", "reference_sha256"},
                    "Bad fingerprint",
                )
                for value in hashes.values():
                    check(len(bytes.fromhex(value)) == 32, "Invalid digest")
                for policy in POLICIES:
                    params[FAMILY + key + "_" + policy] = {
                        "profile": profile,
                        "n": width,
                        "stride": stride,
                        "jobs": jobs,
                        "group": policy == "group",
                        "projection_bytes": size,
                        **hashes,
                    }
    check(
        len(INPUTS) == len({v["inputs_sha256"] for v in INPUTS.values()}) == 18,
        "Reused input",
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
    return cli.audit_rows(data, git, suites(), metadata(), 36)


def comparisons(data, *, inputs=INPUTS):
    """Take median over four process means in microseconds per verifier."""
    results = {}
    for key in inputs:
        rows = []
        for run in cli.RUNS:
            records = {v["workload"]: v for v in data["rows"][run]["lowbit"]}
            series = [
                records[key + "_" + impl]["device_samples_ms"] for impl in POLICIES
            ]
            rows.append([1000 * sum(samples) / len(samples) for samples in series])
        a, b = map(median, zip(*rows, strict=True))
        meta = records[key + "_group"]["params"]
        results[key] = {
            "separate_us": a,
            "group_us": b,
            "ratio": a / b,
            "live": meta["jobs"] / (8 * meta["n"]),
            "wins": sum(t < u for u, t in rows),
            "paired": [u / t for u, t in rows],
        }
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
