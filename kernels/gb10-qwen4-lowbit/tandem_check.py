"""Recompute single-Spark TandemEngine rates from the two public HTTP traces.

Only numerical observations and our derived statistics are retained here.
The source records are fetched separately by the reproducer in the report.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median

import evidence as ev

REVISION = "abc0ebb862557a2e037c1966fe63bc5dfaf2f819"
FILES = {
    "greedy": "0c8bad74f5fec783b2634e73526b5344d4a13a1ac06698e6e7dea5d0fe08cf5f",
    "sampled": "67947ca1ce17771470808c99fd83c326c1efdb7fc8e81e9e471db56e40a1ae31",
}
WEIGHTS = "7d83fac3c8f038eebf69d6373e332853fb5001a7"
TRACES = "c627b9b5b039367918a4560cbbc37906c90e81c9dea819b30a957f7118210af3"
WIDTHS = (1, 2, 4, 8)
SIZES = (2048, 8192, 32768)
DEFAULT = ev.OUT.parent / "tandem.json"


def read_one(row, tokens):
    ev.check(
        row["finish_reason"] == "length"
        and row["cached_tokens"] == 0
        and row["completion_tokens"] == row["events"] == tokens
        and row["x_tandem"] == "raw",
        "Not a complete uncached response",
    )
    return [
        row["prompt_tokens"],
        row["ttft_s"],
        row["t_send"],
        row["t_first"],
        row["t_last"],
        row["t_end"],
    ]


def capture(path, tag):
    data = (path / f"parallel-2026-12-04-nvfp4-{tag}.json").read_bytes()
    ev.check(hashlib.sha256(data).hexdigest() == FILES[tag], "Different card file")
    d = json.loads(data)
    ev.check(
        d["valid"] is True
        and d["profile"] == "qwen4-35b-a3b-nvfp4"
        and d["date"] == "2026-12-04"
        and d["commit"] == "d5011b53"
        and d["build"] == "0.19.0"
        and d["env"]["QSE_WEIGHTS_REVISION"] == WEIGHTS
        and d["env"]["QWEN38_QWEN4_DENSE_FMT"] == "fp8"
        and d["levels_thinking"] == "off"
        and d["args"]["fixed_prompts"] is False
        and d["setup"]["sampling"]["temperature"] == (0 if tag == "greedy" else 0.7)
        and d["setup"]["window"] == 262144
        and d["setup"]["lanes"] == 8
        and d["setup"]["suffix_store"] is d["setup"]["response_cache"] is False
        and d["setup"]["max_tokens"] == 256
        and d["prompts_checked"] == 78
        and len(d["decode"]["warmups"]) == 2,
        "Changed peer setup",
    )
    # Exclude the two decode warmups, 15 simultaneous warmup requests
    # and the single tokenizer probe. Keep all three prefill samples.
    single = {
        k: [read_one(x, 256) for x in runs] for k, runs in d["decode"]["runs"].items()
    }
    prompt = {}
    for depth, block in d["prefill"]["depths"].items():
        rows = [read_one(x, 1) for x in block["runs"]]
        speeds = [round(x[0] / x[1], 1) for x in rows]
        ev.check(
            speeds == [x["prefill_tok_s"] for x in block["runs"]]
            and median(speeds) == block["tok_s"]
            and median(x[0] for x in rows) == block["prompt_tokens"],
            "Changed prompt median",
        )
        prompt[depth] = rows
    groups = {}
    for n, block in d["levels"].items():
        ev.check(not block["invalid"] and len(block["warm"]) == 1, "Invalid round")
        groups[n] = []
        for i, trial in enumerate(block["rounds"], 1):
            ev.check(
                trial["tag"] == f"r{i}"
                and trial["valid"] is True
                and trial["tokens"] == 256 * int(n)
                and trial["proof"]["max_decoding_at_once"] == int(n)
                and trial["proof"]["max_running"] <= int(n),
                "Wrong live concurrency",
            )
            groups[n].append(
                {
                    "rates": [trial["wall_tok_s"], trial["decode_tok_s"]],
                    "streams": [read_one(x, 256) for x in trial["streams"]],
                }
            )
        for i, k in enumerate(("wall_tok_s", "decode_tok_s")):
            ev.check(
                median(r["rates"][i] for r in groups[n]) == block[k], "Wrong median"
            )
    raw = {"single": single, "prompt": prompt, "groups": groups}
    summary = summarize(raw)
    ev.check(
        all(summary["single"][k]["decode"] == d["decode"]["median"][k] for k in single)
        and all(
            summary["groups"][n]["median_ttft"] == round(d["levels"][n]["ttft_s"], 6)
            for n in groups
        ),
        "Wrong single-client or latency medians",
    )
    return raw


def check_row(r, prefill=False):
    n, wait, start, first, last, end = r
    ev.check(
        type(n) is int
        and n > 0
        and all(type(x) in (float, int) and math.isfinite(x) for x in r[1:])
        and 0 <= start < first <= last <= end
        and wait > 0
        and (first == last) is prefill
        and abs(wait - (first - start)) <= 0.000151,
        "Invalid stream or timestamp",
    )


def triple(rows):
    ev.check(isinstance(rows, list) and len(rows) == 3, "Expected three repeats")
    return rows


def summarize(raw):
    ev.check(
        set(raw["groups"]) == {str(n) for n in WIDTHS}
        and set(raw["prompt"]) == {str(n) for n in SIZES}
        and set(raw["single"]) == {"code", "prose"},
        "Missing series",
    )
    singles = {}
    for key, runs in raw["single"].items():
        for row in triple(runs):
            check_row(row)
        singles[key] = {
            "decode": median(round(255 / (x[4] - x[3]), 3) for x in runs),
            "wall": median(round(256 / (x[5] - x[2]), 3) for x in runs),
            "prompts": [x[0] for x in runs],
        }
    prompt = {}
    for depth, runs in raw["prompt"].items():
        for row in triple(runs):
            check_row(row, prefill=True)
            ev.check(abs(row[0] - int(depth)) <= 16, "Wrong context")
        prompt[depth] = {
            "median_len": median(x[0] for x in runs),
            "first": median(x[1] for x in runs),
            "reported": median(round(x[0] / x[1], 1) for x in runs),
            "unrounded": median(round(x[0] / (x[3] - x[2]), 1) for x in runs),
        }
    groups = {}
    for key, trials in raw["groups"].items():
        n = int(key)
        elapsed, decode, latencies, firsts = [], [], [], []
        for trial in triple(trials):
            rows = trial["streams"]
            ev.check(len(rows) == n, "Wrong number of clients")
            for row in rows:
                check_row(row)
            total = max(x[5] for x in rows)
            active = max(x[4] for x in rows) - min(x[3] for x in rows)
            elapsed.append(total)
            decode.append(active)
            latencies.extend(x[5] - x[2] for x in rows)
            firsts.extend(x[1] for x in rows)
            # Public times are rounded independently to 0.1 ms and the
            # two rates to 0.01 tok/s. Check both intervals for overlap.
            for rate, dt, count, error in zip(
                trial["rates"],
                (total, active),
                (256 * n, 255 * n),
                (0.00005, 0.0001),
                strict=True,
            ):
                ev.check(
                    type(rate) in (float, int)
                    and rate > 0
                    and dt > error
                    and count / (dt + error) - 0.005001
                    <= rate
                    <= count / (dt - error) + 0.005001,
                    "Rate incompatible with stream timestamps",
                )
        groups[key] = {
            "wall": median(x["rates"][0] for x in trials),
            "decode": median(x["rates"][1] for x in trials),
            "pooled_wall": round(3 * n * 256 / sum(elapsed), 3),
            "pooled_decode": round(3 * n * 255 / sum(decode), 3),
            "client_wall": round(median(256 / t for t in latencies), 3),
            "median_ttft": round(median(firsts), 6),
            "last_client": round(max(latencies), 4),
        }
    return {"single": singles, "prompt": prompt, "groups": groups}


def result(raw):
    ev.check(set(raw) == set(FILES), "Missing run")
    return {
        "revision": REVISION,
        "weights": WEIGHTS,
        "sha256": FILES,
        "requests": 2 * (3 * (2 + len(SIZES) + sum(WIDTHS))),
        "traces": raw,
        "summary": {k: summarize(v) for k, v in raw.items()},
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path)
    p.add_argument("--record", type=Path, default=DEFAULT)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    if a.folder is None:
        ev.check(not a.write, "Need both public cards to write results")
        raw = ev.read(a.record)["traces"]
    else:
        raw = {k: capture(a.folder, k) for k in FILES}
    out = result(raw)
    ev.check(
        hashlib.sha256(
            json.dumps(raw, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        == TRACES,
        "Changed public measurements",
    )
    if a.write:
        a.record.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    ev.check(out == ev.read(a.record), "Stale public card results")
    for tag, d in out["summary"].items():
        print(tag, d["groups"]["8"])


if __name__ == "__main__":
    main()
