"""Check both activation layouts for every short INT8 projection."""

import argparse
import ast
import hashlib
import json
import subprocess
from pathlib import Path
from statistics import median

import check_hf_focus as cli
from hf_cli_suite import ROOT, Suite, check

KERNEL = "0284440c2b0869b8c79dfd2585e070ee6c3ddc54"
BENCHMARK = "150474c76625e82d3ebe995bc178433a4d5576d3de0478d46e3745d47783472d"
REPORT = cli.REPORT.with_name("hf-narrow-int8.json")
FAMILY = "Qwen4NarrowINT8."
INPUTS = {
    "joint1_narrow": "99858cbc351f2059bdfc0d754c1798842b98d9714c1f2f6c98467c25054a2613",
    "joint1_original": "99858cbc351f2059bdfc0d754c1798842b98d9714c1f2f6c98467c25054a2613",
    "joint2_narrow": "874907af087ebc177c86cfbc2feda9d7db12de210ce3e8392057ced4d17915d3",
    "joint2_original": "874907af087ebc177c86cfbc2feda9d7db12de210ce3e8392057ced4d17915d3",
    "joint3_narrow": "a8ae79714a2b2e2dfcb9f6bfc830bc7335ccc39cb715c71653a0e8a1a25c133f",
    "joint3_original": "a8ae79714a2b2e2dfcb9f6bfc830bc7335ccc39cb715c71653a0e8a1a25c133f",
    "joint4_narrow": "773e28d1a63d5b85a1af198f6e35a465b1e1115bc1f226b02f45a764ca3feb44",
    "joint4_original": "773e28d1a63d5b85a1af198f6e35a465b1e1115bc1f226b02f45a764ca3feb44",
    "joint5_narrow": "9f8e2d45f5078e687db4a76d6b07af7c9343416f3803f78f78df139aecba763c",
    "joint5_original": "9f8e2d45f5078e687db4a76d6b07af7c9343416f3803f78f78df139aecba763c",
    "joint6_narrow": "b784c6edecb25cf1c464f694f8b07e3c5a550aa13210b0d30e5dc666da732a8d",
    "joint6_original": "b784c6edecb25cf1c464f694f8b07e3c5a550aa13210b0d30e5dc666da732a8d",
    "joint7_narrow": "ff8804ad3067eacf479b1efa85143004c30991a694fd183f64b7c2cec30c3153",
    "joint7_original": "ff8804ad3067eacf479b1efa85143004c30991a694fd183f64b7c2cec30c3153",
    "joint8_narrow": "c0d82768db3686cc08023807250ec9a5148cb488180b57ee1e661c6ad03ef2a4",
    "joint8_original": "c0d82768db3686cc08023807250ec9a5148cb488180b57ee1e661c6ad03ef2a4",
    "output1_narrow": "28e65b9ad278d4b7a36ce5b0337fcc87ff61230dbbacf3cd0af450646d851a46",
    "output1_original": "28e65b9ad278d4b7a36ce5b0337fcc87ff61230dbbacf3cd0af450646d851a46",
    "output2_narrow": "506ca278be55b0e623a96999751d2a4efc6ff18d85495b65096b0a959066fce4",
    "output2_original": "506ca278be55b0e623a96999751d2a4efc6ff18d85495b65096b0a959066fce4",
    "output3_narrow": "a44c50b28015d0d7035e293810a889584de76e3a1ed7b4403b95da8357d95232",
    "output3_original": "a44c50b28015d0d7035e293810a889584de76e3a1ed7b4403b95da8357d95232",
    "output4_narrow": "64dfdf05aff27de364c7ab6efd56b14c99d805c3478e3625ea3a61b9671dcff1",
    "output4_original": "64dfdf05aff27de364c7ab6efd56b14c99d805c3478e3625ea3a61b9671dcff1",
    "output5_narrow": "28e84b5787003e94fa30c9ee50c6e023f632edffd5170a25306cb5a8a1a6a727",
    "output5_original": "28e84b5787003e94fa30c9ee50c6e023f632edffd5170a25306cb5a8a1a6a727",
    "output6_narrow": "b11ab2f7a85ab689314bbb7b7df33c6e231dcd843cc071826f54dbd66d6d430a",
    "output6_original": "b11ab2f7a85ab689314bbb7b7df33c6e231dcd843cc071826f54dbd66d6d430a",
    "output7_narrow": "67929d36bbbb64cea5cdd654577df60b8f34e84955803a07c59ae0a7b729b857",
    "output7_original": "67929d36bbbb64cea5cdd654577df60b8f34e84955803a07c59ae0a7b729b857",
    "output8_narrow": "250a72feb8faf849cb290623c53696adc03b01cb96b8c196c8ac27046de220b1",
    "output8_original": "250a72feb8faf849cb290623c53696adc03b01cb96b8c196c8ac27046de220b1",
    "query1_narrow": "18dbe05d399f7a05d520343fb145a3b7b44d695bb30c1823b5ec7e13e14c557e",
    "query1_original": "18dbe05d399f7a05d520343fb145a3b7b44d695bb30c1823b5ec7e13e14c557e",
    "query2_narrow": "18dc81a1d22a0e1356aae1614b2d6e1c5efe1fc2b37a8da7cb6105764093dc77",
    "query2_original": "18dc81a1d22a0e1356aae1614b2d6e1c5efe1fc2b37a8da7cb6105764093dc77",
    "query3_narrow": "a46397d32cbc8b269785fa9583bb13bb0dff088f19a0100e92c096286d4afcfb",
    "query3_original": "a46397d32cbc8b269785fa9583bb13bb0dff088f19a0100e92c096286d4afcfb",
    "query4_narrow": "44c4b39c45ed4ba2764a44de105b6b6687492157c83edb20763a422aa7adda02",
    "query4_original": "44c4b39c45ed4ba2764a44de105b6b6687492157c83edb20763a422aa7adda02",
    "query5_narrow": "c21458cff6678cd31b9e96e39bc7731ffe61688e6f389f546d99f52d768967ca",
    "query5_original": "c21458cff6678cd31b9e96e39bc7731ffe61688e6f389f546d99f52d768967ca",
    "query6_narrow": "bfa44abfa6d31528a3d7611d34eb75670362ab5147df84f4fb0d4c8a0e23a8cf",
    "query6_original": "bfa44abfa6d31528a3d7611d34eb75670362ab5147df84f4fb0d4c8a0e23a8cf",
    "query7_narrow": "63526459029b26db82a4c948feca622f3763f241ea44d4681e097efdbff23ae3",
    "query7_original": "63526459029b26db82a4c948feca622f3763f241ea44d4681e097efdbff23ae3",
    "query8_narrow": "40c30bc90e76c5205fea46e6562083eb0aa7fad7e233e1d5e3157bf6f76c2f68",
    "query8_original": "40c30bc90e76c5205fea46e6562083eb0aa7fad7e233e1d5e3157bf6f76c2f68",
}


def metadata():
    return {**cli.metadata(), "kernel": KERNEL, "benchmark": {"lowbit": BENCHMARK}}


SHAPES = tuple(
    (name + str(n), k, m, n)
    for name, k, m in (
        ("joint", 2048, 12288),
        ("query", 2048, 8192),
        ("output", 4096, 2048),
    )
    for n in range(1, 9)
)


def suites():
    params = {}
    for part, k, n, pos in SHAPES:
        dig = INPUTS[part + "_original"]
        check(len(dig) == 64 and bytes.fromhex(dig).hex() == dig, "Invalid fixture")
        for mode in ("original", "narrow"):
            case = part + "_" + mode
            check(INPUTS[case] == dig, "Different projection inputs")
            params[FAMILY + case] = {
                "part": part,
                "input_width": k,
                "output_width": n,
                "positions": pos,
                "narrow": mode == "narrow",
                "output_elements": pos * n,
                "input_sha256": dig,
            }
    check(len(INPUTS) == 48 and len(set(INPUTS.values())) == 24, "Missing fixture")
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
        if isinstance(o, ast.ClassDef) and o.name == "Qwen4NarrowINT8"
    ]
    (node,) = [
        o for o in cls.body if isinstance(o, ast.AnnAssign) and o.target.id == "shapes"
    ]
    expr = ast.parse(
        'tuple((name+str(n),k,m,n)for name,k,m in (("joint",2048,12288),("query",2048,8192),("output",4096,2048))for n in range(1,9))',
        mode="eval",
    )
    check(ast.dump(node.value) == ast.dump(expr.body), "Wrong shapes")
    check(hashlib.sha256(src).hexdigest() == BENCHMARK, "Wrong benchmark source")


def verify(data, git):
    if git:
        check_counts()
    return cli.audit_rows(data, git, suites(), metadata(), 48)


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
    for name, values in sorted(times.items()):
        print(name, round(median(values), 3), [round(v, 3) for v in values])


if __name__ == "__main__":
    main()
