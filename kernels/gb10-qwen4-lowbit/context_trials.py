"""Audit the pinned TensorFold C1 and C4 trial tables. No server or model required."""

import argparse
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path

RECIPE = "1d3ee76300210eea93202f0ca38ff0e7fa3f7583"
CORPUS = "af6d8a42488bbc7686e34b7fb37b609a7e403b65"
EXPECTED = {
    "data/streams-v1.6.0.csv": "412635a60f69b91259b0f8e2974ff4c8841d8f2e01ae7e460b118473432615bc",
    "data/stream-trials-v1.6.0.csv": "f5deeba692b837563ec380f17212582f87f9d52da5d1161669c8b6f050d3b696",
    "corpus/0.5k.txt": "ac572a9439c16efbebb625a30c649ffb361a1e6e573b4d724c944ce2e2a33ad7",
    "corpus/contexts_code/0.5k.txt": "6e4a6be7aef00feb479c52c50a9be9c45e78bdf5f167949a2757094704aa1c1e",
    "corpus/1k.txt": "a5a27459ce474462484c75f06e518e45558a609086912913b12112b0940909c1",
    "corpus/contexts_code/1k.txt": "bcb7115dc784aeacb6163cfd4c00195bbc16a481794fe2d7a56794a6a61c9334",
    "corpus/2k.txt": "d24d1f786e0a3824dfa38f12800897b1c119327b491a9865ce1a457171b6ce54",
    "corpus/contexts_code/2k.txt": "2373fde9bc53b8d196e06851dbf62759d210df3712f6ca2b1ff0dbaeb8314e44",
    "corpus/4k.txt": "7486d1e99e9f4b170693cd2b7cca835e520b06d4966b05dbd9cb61d9d411e1c7",
    "corpus/contexts_code/4k.txt": "fd68a1b4257107294dd6d91485997d51d65e86169b78931664e81c47f15900e7",
    "corpus/8k.txt": "1c1ed3f05bb7ef065f37b735098b3d3038fe6e275e3e84f84b4f48acb20eefaa",
    "corpus/contexts_code/8k.txt": "6086aae335165c16f36f23af09d16bfbe1af7d54efab97638d13aa701381a2e6",
    "corpus/16k.txt": "4acbddff52e6f935fbc26fb9ecf62ed9d4b8042d3ae636a8cbb96d5f93434668",
    "corpus/contexts_code/16k.txt": "7dd468dc4b3b3221348194ff31e8a7a37baab2cc407ddd18a2b537de24945f46",
}
LENGTHS = (
    514,
    561,
    885,
    1124,
    2132,
    2202,
    4170,
    4348,
    8241,
    8708,
    16422,
    17475,
    32719,
    35194,
    65225,
    69898,
    129223,
    123740,
    260595,
    248310,
)
SIZES = (0.5, 1, 2, 4, 8, 16, 32, 64, 128, 256)
LIMIT = 128
OUT = Path(__file__).resolve().parents[2] / "reports/qwen4-gb10/gb10-01/context"
METRICS = (
    "wall_tps",
    "decode_tps",
    "prefill_tps",
    "ttft_s",
    "ttft_p95_s",
    "aggregate_decode_tps",
)
MEASURED = range(12)
PIN = "5ae11282651e4fddd12f458d7d1d546680ab4b80b3559f213ba172b36a584356"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def corpus(index):
    check(type(index) is int and index in range(20), "Unknown request")
    return "code" if index % 2 else "prose"


def filename(i):
    kind = "contexts_code/" if corpus(i) == "code" else ""
    return "corpus/" + kind + f"{SIZES[i // 2]:g}k.txt"


def read(folder, name):
    raw = (folder / name).read_bytes()
    check(
        hashlib.sha256(raw).hexdigest() == EXPECTED[name],
        "Different upstream file " + name,
    )
    return raw.decode("utf-8")


def render(tok, folder, index):
    # Match the token count with our own distinct nine-token prefix.
    # Identical text for the prefix used by the external server is unknown.
    prompt = f"Input {index + 1:02d} of 20\n" + read(folder, filename(index))
    ids = tok.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
        return_dict=False,
    )
    check(
        len(ids) == LENGTHS[index]
        and all(type(n) is int and 0 <= n < 248320 for n in ids),
        "Changed IDs or chat template",
    )
    return ids, {
        "index": index,
        "corpus": corpus(index),
        "tokens": len(ids),
        "text_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        "ids_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
    }


def key(row):
    m, i, n = row["model"], int(row["index"]), int(row["width"])
    check(
        m in ("qwen", "aeon")
        and n in (1, 4)
        and row["corpus"] == corpus(i)
        and float(row["target_k"]) == SIZES[i // 2]
        and int(row["prompt"]) == LENGTHS[i],
        "Changed model, width or request",
    )
    check(
        all(
            row[k] == "1"
            for k in ("same_tokens", "same_text", "parity_checked", "eligible")
        )
        and row["same_speculation"] in ("0", "1")
        and row["all_overlap"] in ("0", "1")
        and row["aggregate_eligible"] == row["all_overlap"],
        "Incomplete external parity",
    )
    return m, i, n


def check_trial(row, n):
    c = int(row["rep"])
    check(
        c in (1, 2, 3)
        and int(row["cached_sum"]) == 0
        and int(row["complete"]) == n
        and int(row["peak"]) == n
        and int(row["generated_sum"]) == n * LIMIT
        and 0 <= int(row["queued"]) < n
        and int(row["thermal_flags"]) >= 0,
        "Partial or cached trial",
    )
    for field in METRICS:
        if row["all_overlap"] != "1" and field == "aggregate_decode_tps":
            check(row[field] == "", "Reported throughput without overlap")
        else:
            v = float(row[field])
            check(math.isfinite(v) and v > 0, "Invalid time or rate")
    check(
        math.isclose(
            float(row["wall_tps"]) * float(row["wall_s"]), n * LIMIT, rel_tol=1e-10
        )
        and (float(row["overlap_s"]) > 0) == (row["all_overlap"] == "1")
        and (n != 1 or row["all_overlap"] == "1"),
        "Wrong wall clock or overlap",
    )
    return c


def summarize(group, rows):
    width = int(group["width"])
    check(
        len(rows) == 3
        and {int(r["rep"]) for r in rows} == {1, 2, 3}
        and int(group["reps"]) == 3
        and int(group["requests"]) == int(group["complete"]) == 3 * width
        and all(
            r["all_overlap"] == group["all_overlap"]
            and r["same_speculation"] == group["same_speculation"]
            for r in rows
        ),
        "Incomplete repetitions",
    )
    result = {
        "index": int(group["index"]),
        "width": width,
        "tokens": int(group["prompt"]),
        "overlap": group["all_overlap"] == "1",
        "same_draft": group["same_speculation"] == "1",
        "thermal_batches": sum(int(r["thermal_flags"]) > 0 for r in rows),
    }
    for metric in METRICS:
        if metric == "aggregate_decode_tps" and not result["overlap"]:
            check(group[metric] == "", "Missing overlap")
            continue
        values = [float(t[metric]) for t in rows]
        for suffix, op in (("", statistics.median), ("_min", min), ("_max", max)):
            check(
                float(group[metric + suffix]) == op(values),
                "Summary differs from trials",
            )
        if metric in ("wall_tps", "decode_tps", "prefill_tps", "ttft_s"):
            result[metric] = statistics.median(values)
    return result


def collect(trials, groups):
    data = {}
    for row in trials:
        k = key(row)
        tag = (*k, check_trial(row, k[-1]))
        check(tag not in data, "Repeated timing")
        data[tag] = row
    check(
        len(data) == 240, "Expected 20 prompts × two models × two widths × three trials"
    )
    result = {}
    for group in groups:
        k = key(group)
        check(k not in result, "Repeated summary")
        result[k] = summarize(group, [data[(*k, c)] for c in (1, 2, 3)])
    check(len(result) == 80, "Missing summary")
    return {
        "recipe": RECIPE,
        "corpus": CORPUS,
        "sources": EXPECTED,
        "batches": len(data),
        "requests": sum(k[2] for k in data),
        "overlap": sum(int(r["all_overlap"]) for r in data.values()),
        "thermal_batches": sum(int(r["thermal_flags"]) > 0 for r in data.values()),
        "changed_draft_pairs": sum(
            not v["same_draft"] for (m, i, n), v in result.items() if n == 1
        ),
        "stock": [result["qwen", i, n] for i in range(20) for n in (1, 4)],
    }


def digest(record):
    return hashlib.sha256(
        json.dumps(
            record, allow_nan=False, sort_keys=True, separators=(",", ":")
        ).encode()
    ).hexdigest()


def audit(record):
    check(digest(record) == PIN, "Different stock results")
    return record


def extract(folder):
    return collect(
        *(
            csv.DictReader(read(folder, "data/" + stem + "-v1.6.0.csv").splitlines())
            for stem in ("stream-trials", "streams")
        )
    )


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--folder", type=Path, default=OUT)
    arg.add_argument("--source", type=Path)
    arg.add_argument("--write", action="store_true")
    a = arg.parse_args()
    path = a.folder / "tensorfold.json"
    if a.source:
        value = audit(extract(a.source))
        if a.write:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(value, indent=2) + "\n")
        else:
            check(value == json.loads(path.read_text()), "Published table changed")
    elif a.write:
        arg.error("Use --source with --write")
    value = audit(json.loads(path.read_text()))
    print(
        value["batches"],
        "batches",
        value["requests"],
        "requests",
        value["overlap"],
        "overlap",
        value["thermal_batches"],
        "thermal flags",
    )
