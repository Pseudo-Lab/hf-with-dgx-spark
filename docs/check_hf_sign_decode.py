"""Compare scalar, streaming and single-row GB10 decoders on identical packed tables."""

import argparse
import json
from pathlib import Path
from statistics import median

import check_hf_focus as cli
from hf_cli_suite import Suite, check

KERNEL = "f8e0a77682da6ea905af64316192bb456e2c1e79"
BENCHMARK = "b2f23be3fac8973ba6bcbad445ef6e25e064433e8c89130bd69e2544afb925aa"
REPORT = cli.REPORT.with_name("hf-sign-decode.json")
FAMILY = "Qwen4SignDecode."
INPUTS = {
    "down2_repeat": {
        "inputs_sha256": "3502f08a581afeda38d5f02051c1e430e10a7d79f7d6cc59732ca451c95a746f",
        "reference_sha256": "25562fed7c5141927455d927f1be4fee251bcf584e855d8deda57af52f4bf71a",
    },
    "down2_rotate": {
        "inputs_sha256": "6fdaf572afc94f2c6719689b6bb97d78b7e4a91ffbc042f6db9f46b15a3b8807",
        "reference_sha256": "aa4685e988e3994e475ade5ebf23e8f2454496c2a0db1dc686801be33980395c",
    },
    "down3_repeat": {
        "inputs_sha256": "15e5a6b297920f4140be461e006f4d14bb63848530e2ce12051d3c668274094c",
        "reference_sha256": "7dfebd39510ffc550770fa663613ae1dd73d339bbf222c9e4a16a98d6d154323",
    },
    "down3_rotate": {
        "inputs_sha256": "a4c1573b18eff5ed26143887270c831e139ca614565dd39af20e1d63417e695b",
        "reference_sha256": "d93b7f4fe99777b2e3386f90f778f0653d774570c7163c1abc6a30f5eb85f5e1",
    },
    "up2_repeat": {
        "inputs_sha256": "b90294796998f3cddca526f3c328e6ee3e51c3fad471372ae9eb8d332ce8b524",
        "reference_sha256": "b1bb3a9b5d80ddec6c3e1228b7b7688cdd38fbf7aeef2ac9261d732ec792c8c8",
    },
    "up2_rotate": {
        "inputs_sha256": "ab1215b3b5763b65ec5869cd2c45bb944265c53091a03c3f1459bab0cea4d8c2",
        "reference_sha256": "21d47f85c351339990ea5707f1f4361aa484ff64d124e7a211e27057088c6b8a",
    },
    "up3_repeat": {
        "inputs_sha256": "7cba5de3ee2e85dc7acec612f6d050a3e33001544da966ac26cc79bd6dc1c853",
        "reference_sha256": "7ed6f091f6b4885f0ca753978d243f8bec7e0db4fab54de76a55edb425c44e28",
    },
    "up3_rotate": {
        "inputs_sha256": "17df3e6c5b186186b8a8ba389664bc597cb1bc89380ff331b576e0b32a28b065",
        "reference_sha256": "82195c65ab834d38c782b24c1f74c45ff7d4caf0e44dd9ad3e3c33e3d12bc115",
    },
}
POLICIES = ("canonical", "stream", "token")


def metadata():
    return {**cli.metadata(), "kernel": KERNEL, "benchmark": {"lowbit": BENCHMARK}}


def suites():
    params = {}
    for side, k in (("up", 2048), ("down", 512)):
        m = 1024 if k == 2048 else 2048
        for bits in (2, 3):
            width = bits * 8 + 7
            for shape, count in (("repeat", 1), ("rotate", 16)):
                key = f"{side}{bits}_{shape}"
                hashes = INPUTS[key]
                check(
                    set(hashes) == {"inputs_sha256", "reference_sha256"},
                    "Bad fingerprint",
                )
                for value in hashes.values():
                    check(len(bytes.fromhex(value)) == 32, "Invalid digest")
                for policy in POLICIES:
                    suffix = "" if policy == "canonical" else "_" + policy
                    params[FAMILY + key + "_" + policy] = {
                        "groups": count,
                        "bits": bits,
                        "up": side == "up",
                        "policy": policy,
                        "bytes": k * m * 8 * count * width // 64 + 2048,
                        "entry": f"sign128_{width}{suffix}_{side}",
                        **hashes,
                    }
    check(
        len(INPUTS) == len({v["inputs_sha256"] for v in INPUTS.values()}) == 8,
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
    return cli.audit_rows(data, git, suites(), metadata(), 24)


def comparisons(data):
    """Median of four CUDA means in µs per call, including the common output stack."""
    results = {}
    for key in INPUTS:
        count = 16 if key.endswith("_rotate") else 1
        rows = []
        for run in cli.RUNS:
            records = {v["workload"]: v for v in data["rows"][run]["lowbit"]}
            series = [
                records[key + "_" + impl]["device_samples_ms"] for impl in POLICIES
            ]
            rows.append(
                [1000 * sum(samples) / len(samples) / count for samples in series]
            )
        base, stream, token = map(median, zip(*rows, strict=True))
        results[key] = {
            "canonical_us": base,
            "stream_us": stream,
            "token_us": token,
            "ratio": base / token,
            "vs_stream": stream / token,
            "wins": sum(t < a for a, _, t in rows),
            "best": sum(t < min(a, b) for a, b, t in rows),
            "paired": [[a / t, b / t] for a, b, t in rows],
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
