"""Compare the definitions of GB10 serving rates using public vLLM and KREW results."""

import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import median

import evidence as ev

HERE = ev.OUT.parent
ARCHIVE = "https://forums.developer.nvidia.com/uploads/short-url/sUBICcKZw2istIuXV0KZm6ktcyf.gz"
SHA = "456152d453a742e3ab28b04d6a53b60fd7b901ea16fc04bb894141f4c7ec3d55"
LIMITS = {1: 10, 5: 20, 10: 40, 20: 80, 50: 200}


# Small numerical extract for offline review. The original log archive
# additionally holds per-request latencies and other deployments.
# Columns: concurrency, requests, total input and output tokens, wall s,
# sum, p50 and p99 of latency s, median and p99 TTFT ms, median TPOT ms.
PEER = [
    [
        1,
        10,
        10460,
        2560,
        86.54996344295796,
        86.54745418415405,
        8.638114428031258,
        8.738518993952312,
        317.09606252843514,
        437.3135835956782,
        32.605824362961386,
    ],
    [
        5,
        20,
        20920,
        5120,
        59.700907637015916,
        298.111144061666,
        14.854658135503996,
        15.645387844066136,
        762.8981645102613,
        1416.7308665474409,
        55.29222321381573,
    ],
    [
        10,
        40,
        41840,
        10240,
        87.92847599403467,
        876.4865651743021,
        21.911853050463833,
        23.936616030987352,
        893.6390245216899,
        2898.4149505919772,
        81.81016558425172,
    ],
    [
        20,
        80,
        86397,
        20480,
        128.29396720801014,
        2550.9263426242396,
        31.717961004935205,
        36.32764283299912,
        958.7850685347803,
        5885.0911291409275,
        120.03969953934133,
    ],
    [
        50,
        200,
        216999,
        51200,
        211.14077930303756,
        10426.995982631925,
        51.58885331999045,
        65.28217600402422,
        1098.3935139956884,
        15388.253741554214,
        196.81863077258802,
    ],
]


def nearest(values):
    return sorted(values)[(99 * len(values) - 1) // 100]


def load_peer(path):
    blob = path.read_bytes()
    ev.check(hashlib.sha256(blob).hexdigest() == SHA, "Unexpected GB10 forum archive")
    data = json.loads(gzip.decompress(blob))
    ev.check(len(data["runs"]) == 40, "Expected all configurations")
    picked = {}
    for item in data["runs"]:
        if item["configuration"] != "qwen4":
            continue
        x = item["result"]
        cap = x["max_concurrency"]
        n = x["completed"]
        lat = x["latencies"]
        ev.check(
            cap not in picked
            and n == LIMITS[cap] == x["num_prompts"] == len(lat)
            and x["model_id"] == "qwen4-35b-a3b"
            and x["backend"] == "openai-chat"
            and x["request_rate"] == "inf"
            and x["failed"] == 0
            and x["total_output_tokens"] == n * 256
            and all(math.isfinite(t) and t > 0 for t in lat)
            and math.isclose(
                x["output_throughput"], n * 256 / x["duration"], rel_tol=1e-12
            ),
            "Invalid Qwen4 serving record",
        )
        picked[cap] = [
            cap,
            n,
            x["total_input_tokens"],
            x["total_output_tokens"],
            x["duration"],
            sum(lat),
            median(lat),
            nearest(lat),
            x["median_ttft_ms"],
            x["p99_ttft_ms"],
            x["median_tpot_ms"],
        ]
    ev.check(picked.keys() == LIMITS.keys(), "Missing caps")
    return [picked[k] for k in LIMITS]


def local(profile, width):
    if width == 1:
        path = HERE / "raw-http" / f"{profile}-one.json"
    elif width == 32:
        path = HERE / "spark-http/result.json"
    else:
        path = HERE / "mtp-http" / f"{profile}-c{width}.json"
    d = ev.read(path)
    stamp = d.pop("verified")
    ev.check(stamp == ev.fingerprint(d), "Unexpected serving record")
    if width == 1:
        runs = [r for r in d["runs"] if "r0.jsonl" not in r["name"]]
    elif width == 32:
        runs = [r for r in d["runs"] if r["kind"] == "http"]
    else:
        runs = [r for p in d["passes"] if p["mode"] == "mtp" for r in p["runs"][1:]]
    clients = [c for r in runs for c in r["clients"]]
    n = len(clients)
    count = 512 if width == 32 else 128
    ev.check(
        n == (128 if width == 32 else width * 6)
        and all(
            c["finish"] == "length" and c["usage"]["completion_tokens"] == count
            for c in clients
        ),
        "Changed serving shape",
    )
    elapsed = [c["elapsed"] / 1e9 for c in clients]
    first = [c["chunks"][0] / 1e6 for c in clients]
    tpot = [(c["chunks"][-1] - c["chunks"][0]) / 1e6 / (count - 1) for c in clients]
    wall = sum(r["wall"] for r in runs) / 1e9
    return [
        width,
        n,
        sum(c["usage"]["prompt_tokens"] for c in clients),
        count * n,
        wall,
        sum(elapsed),
        median(elapsed),
        nearest(elapsed),
        median(first),
        nearest(first),
        median(tpot),
    ]


def entry(values):
    cap, n, inputs, outputs, duration, seconds, p50, p99, first, slow, tpot = values
    ev.check(
        all(math.isfinite(v) and v > 0 for v in values)
        and first <= slow
        and p50 <= p99
        and seconds <= cap * duration,
        "Invalid rate inputs",
    )
    return f"| {cap} | {n} | {inputs / n:,.3f} | {outputs // n} | {seconds / duration:.2f} | {outputs / duration:.2f} | {1000 / tpot:.2f} | {first:,.1f} | {slow:,.1f} | {p50:.2f} | {p99:.2f} |"


START = "<!-- start GB10 serving rows -->"
END = "<!-- end GB10 serving rows -->"


def table():
    lines = [START]

    def section(name, rows):
        lines.extend(
            [
                "",
                "**" + name + "**",
                "",
                "| 동시 상한 | 건수 | 건당 입력 | 건당 출력 | 평균 동시 | 합계 토큰/초 | 요청당 토큰/초 | 첫 응답 중앙값 ms | 첫 응답 p99 ms | 완료 중앙값 s | 완료 p99 s |",
                "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        lines.extend(entry(r) for r in rows)

    section("Dell Pro Max GB10, vLLM FP8 가중치와 BF16 KV, 무작위 채팅", PEER)
    section(
        "DGX Spark, KREW BF16 무손실, LocalAI 입력",
        [local("lossless-plus", w) for w in (1, 4, 8)],
    )
    section(
        "DGX Spark, KREW W3, LocalAI 입력 및 32건의 GPUwerk 동시 요청",
        [local("ring-mid", w) for w in (1, 4, 8, 32)],
    )
    return "\n".join([*lines, "", END])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, help=ARCHIVE)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    if a.archive:
        ev.check(PEER == load_peer(a.archive), "Changed vLLM rate inputs")
    ev.check(
        [r[0] for r in PEER] == list(LIMITS)
        and all(LIMITS[c] == n and gen == n * 256 for c, n, _, gen, *rest in PEER),
        "Incomplete public data",
    )
    file = HERE.parent / "community.md"
    text = file.read_text()
    ev.check(
        text.count(START) == text.count(END) == 1
        and text.index(START) < text.index(END),
        "Missing rate table",
    )
    new = text.split(START)[0] + table() + text.split(END)[1]
    if a.write:
        file.write_text(new)
    ev.check(file.read_text() == new, "Stale serving metrics")
    print(
        "350 public serving requests and 284 local responses, rates and latency percentiles"
    )


if __name__ == "__main__":
    main()
