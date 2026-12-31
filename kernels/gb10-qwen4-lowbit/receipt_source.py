"""Read only pinned TensorFold receipt data, never run remote benchmark code."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import evidence as ev
import spark_loopback as wire

OUT = ev.OUT.parent / "receipt-gb10"
REPO = "cantkow/TensorFold"
REV = "305fc6bfc812877408ca70a6a084a65cd9cfe764"
FILES = (
    "tools/receipt_prompts.json",
    "docs/receipts/flashnext-cuda-gb10/perf-receipt.json",
)
PACK = "5647c3607229fbb83869ab2b88e0bdf48527425d4d2c887144e54bdcbddfed5d"
RECEIPT = "b53aa49bce4d3a8cad3b36a3307c8c679fd5a7830bb3239a935b637730ee9617"
IDS = ("prose_greedy", "code_greedy", "reasoning_greedy")
ORDER = ("base", "head", "head", "base")
NAMES = (*IDS, "prose_seeded")
SIZES = (41, 48, 59, 35)
TOKENS = (128, 128, 128, 64)
PIN = "a5cebab54eeab0b9ffa2fc39098146014dfa695b42aeb9b8453a632107fa1ca0"


def canonical(x):
    return hashlib.sha256(
        json.dumps(x, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()
    ).hexdigest()


def get(folder, *, fetch=False):
    paths = []
    for key in FILES:
        path = folder / Path(key).name
        if fetch and not path.exists():
            from urllib.request import urlopen

            url = f"https://raw.githubusercontent.com/{REPO}/{REV}/{key}"
            path.parent.mkdir(parents=True, exist_ok=True)
            with urlopen(url, timeout=45) as resp:
                data = resp.read(65537)
            ev.check(len(data) < 65537, "Unexpected data size")
            expected = PACK if key == FILES[0] else RECEIPT
            d = json.loads(data)
            ev.check(
                (canonical(d) if expected == PACK else signature(d)) == expected,
                "Different source",
            )
            with path.open("xb") as f:
                f.write(data)
        paths.append(path)
    p, d = map(ev.read, paths)
    ev.check(
        canonical(p) == d["pack_sha256"] == PACK
        and signature(d) == d["receipt_sha256"] == RECEIPT,
        "Different TensorFold files",
    )
    return p, d


def signature(d):
    return canonical(
        {k: v for k, v in d.items() if k not in ("receipt_sha256", "attestation")}
    )


def pool(rows):
    """Invert the published rounded rates. Weight by time, not prompt count."""
    count = sum(x["tokens"] for x in rows)
    elapsed = sum(x["tokens"] / x["tok_s"] for x in rows)
    start = sum(x["ttft_s"] for x in rows)
    return {
        "tokens": count,
        "output_tps": count / elapsed,
        "wall_tps": count / (elapsed + start),
        "mean_first_ms": start * 1e3 / len(rows),
    }


def report(data):
    ev.check(
        data["revision"] == REV
        and data["receipt"] == RECEIPT
        and data["pack"] == PACK
        and tuple(data["order"]) == ORDER
        and len(data["rates"]) == 4,
        "Different receipt",
    )
    a, b, c, d = data["rates"]
    ev.check(
        all(math.isfinite(t) and t > 0 for t in data["rates"]), "Invalid measurement"
    )
    before, after = (a + d) / 2, (b + c) / 2
    published = {
        "mean_base_tok_s": round(before, 3),
        "mean_head_tok_s": round(after, 3),
        "gain_pct": round((after - before) / before * 100, 3),
        "base_noise_pct": round(abs(d - a) / min(d, a) * 100, 3),
    }
    ev.check(data["published"] == published, "Different ABBA summary")
    out = {"all": published}
    for tag, rate in (("base", d), ("head", c)):
        rows = data[tag]
        ev.check([r["id"] for r in rows] == list(NAMES), "Missing receipt case")
        for r, n, p in zip(rows, TOKENS, SIZES, strict=True):
            ev.check(
                r["prompt_tokens"] == p
                and r["tokens"] == n
                and r["cached_tokens"] == 0
                and all(math.isfinite(r[z]) and r[z] > 0 for z in ("tok_s", "ttft_s")),
                "Invalid prompt, reuse or duration",
            )
        full = pool(rows)
        ev.check(abs(full["output_tps"] - rate) < 0.002, "Expected final rounds")
        out[tag] = {"greedy": pool(rows[:3]), "with_sampling": full}
    ev.check(ev.fingerprint(data) == PIN, "Wrong public comparison")
    return out


def extract(p, d):
    env = d["environment"]
    ev.check(
        env["chip"] == "gb10"
        and env["draft"] is False
        and env["arch"] == "aarch64"
        and "EXL3-8bpw" in env["checkpoint_id"]
        and d["draft_check"] is None,
        "Different environment",
    )
    ev.check(
        d["control"]["diverged"]
        and d["control"]["base_token_sha256"] != d["control"]["alt_token_sha256"],
        "Invalid seeded control",
    )
    pairs = d["prompts"]
    ev.check(
        {*NAMES, "logprobs_long"} == set(pairs)
        and all("skipped" in pairs["logprobs_long"][k] for k in ("base", "head")),
        "Missing skip",
    )
    result = {
        "repository": REPO,
        "revision": REV,
        "receipt": RECEIPT,
        "pack": PACK,
        "published": d["summary"],
        "order": d["order"],
        "rates": [],
        "base": [],
        "head": [],
    }
    for i, (arm, t) in enumerate(zip(ORDER, d["rounds"], strict=True)):
        ev.check(i == t["index"] and t["arm"] == arm, "Wrong run order")
        result["rates"].append(t["agg_tok_s"])
    for pid in NAMES:
        row = pairs[pid]
        ev.check(
            row["token_equal"]
            and all(
                row["base"][k] == row["head"][k]
                for k in ("token_sha256", "output_sha256")
            ),
            "Changed external answers",
        )
        for arm in ("base", "head"):
            meta = row[arm]
            ev.check(meta["complete"], "Incomplete stream")
            result[arm].append(
                {
                    "id": pid,
                    **{
                        k: meta[k]
                        for k in (
                            "tokens",
                            "cached_tokens",
                            "prompt_tokens",
                            "ttft_s",
                            "tok_s",
                        )
                    },
                }
            )
    inputs = []
    for case, tag, n in zip(p["prompts"][:3], IDS, SIZES[:3], strict=True):
        messages = case["messages"]
        ev.check(
            case["id"] == tag
            and case["sampling"] == "greedy"
            and case["max_tokens"] == 128
            and case["temperature"] == 0
            and case["seed"] is None
            and len(messages) == 1
            and messages[0]["role"] == "user",
            "Wrong greedy suite",
        )
        text = messages[0]["content"]
        inputs.append(
            {
                "name": tag,
                "tokens": n,
                "text": hashlib.sha256(text.encode()).hexdigest(),
                "client": hashlib.sha256(wire.body(text, 128)).hexdigest(),
            }
        )
    result["inputs"] = inputs
    result["exactness"] = canonical(
        [[k, pairs[k]["head"]["token_sha256"]] for k in sorted(NAMES)]
    )
    ev.check(
        result["exactness"] == d["exactness_sha256"], "Wrong external token digests"
    )
    return result


def prompts(folder):
    p, d = get(folder)
    report(extract(p, d))
    return [z["messages"][0]["content"] for z in p["prompts"][:3]]


def load(folder=OUT):
    data = ev.read(folder / "external.json")
    ev.check(report(data) == ev.read(folder / "rates.json"), "External rates changed")
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=OUT)
    p.add_argument("--source", type=Path)
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    if a.source:
        table = extract(*get(a.source, fetch=a.fetch))
        rates = report(table)
        if a.write:
            a.folder.mkdir(exist_ok=True, parents=True)
            for name, v in (("external", table), ("rates", rates)):
                with (a.folder / (name + ".json")).open("x") as f:
                    json.dump(v, f, indent=2, allow_nan=False)
                    f.write("\n")
        ev.check(table == load(a.folder), "External receipt mismatch")
    else:
        ev.check(not a.fetch and not a.write, "Specify the external data directory")
    print(report(load(a.folder)))
