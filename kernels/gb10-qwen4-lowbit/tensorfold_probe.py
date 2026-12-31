"""Time a pinned TensorFold instance on a private loopback network.

Return generated token IDs to a private file. Publish only the allowlisted
measurements and digests from tensorfold_score.py. Do not stream or estimate
time to first token from prefill time.
"""

import argparse
import hashlib
import json
import os
import subprocess
import time
import urllib.request
from contextlib import contextmanager
from pathlib import Path

ROOT = "http://127.0.0.1:8888"
DECK = "75d6e929ba05149feefa0faad6cc7a7ae7c455cff37d977c40abce400aa80b1f"
WEIGHTS = "9a0539d8a6e768cd68056cb1481b3fd0986f508d"
DRAFT = "cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7"
SOURCE = "51ecba35b7f521d29585d5756b57ac28a8382994"
IMAGE = "vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286"
ENV = {
    "API_HOST": "127.0.0.1",
    "API_PORT": "8888",
    "MODEL_DIR": "/model",
    "DRAFT_DIR": "/draft",
    "CACHE_ROOT": "/cache",
    "ENABLE_VISION": "0",
    "CONTEXT_LENGTH": "4096",
    "MAX_TOKENS": "512",
    "PARALLEL_SLOTS": "2",
    "KV_DTYPE": "fp8",
    "TENSORFOLD_KEEP_PREFIXES": "0",
    "TENSORFOLD_MEMORY_RESERVE_GIB": "24",
    "TENSORFOLD_PREFILL_ROWS": "4096",
    "TF_QWEN4_PREFILL_HC_FUSE": "1",
    "TF_QWEN_DRAFT_BULK_TAPS": "0",
    "TENSORFOLD_NO_UPDATE_CHECK": "1",
}
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
FIELDS = (
    "cached",
    "prefill_s",
    "decode_s",
    "decode_tps",
    "rounds",
    "drafted",
    "accepted",
    "drafts",
)


def fingerprint(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def config():
    return {
        "source": SOURCE,
        "image": IMAGE,
        "model": WEIGHTS,
        "drafter": DRAFT,
        "workload": DECK,
        "options": ENV,
        "client_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }


@contextmanager
def service(log):
    with log.open("w") as out:
        proc = subprocess.Popen(
            ["bash", "/recipe/scripts/serve_direct.sh"],
            stderr=subprocess.STDOUT,
            stdout=out,
            env={**os.environ, **ENV},
        )
        try:
            for _ in range(1000):
                if proc.poll() is not None:
                    raise RuntimeError("Server exited before readiness")
                try:
                    with OPENER.open(ROOT + "/v1/models", timeout=2) as response:
                        if response.status == 200 and json.load(response)["data"]:
                            break
                except OSError:
                    pass
                time.sleep(1)
            else:
                raise TimeoutError("Startup did not complete")
            yield
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


def schedule(data, smoke=False):
    # A fixed script for both modes. No prompt reuse may be served from cache.
    for i in range(1 if smoke else 3):
        for key in ["short", "code"] if i != 1 else ["code", "short"]:
            yield "fixed", key, i, data["cases"][key]
    for r in data["public"]["samples"][: 1 if smoke else None]:
        yield "public", r["tag"], 0, r
    for i in range(1 if smoke else 3):
        for key in ("prose", "code"):
            yield "quick", key, i, data["quick"]["cases"][key]
        for r in data["cases_peer"][: 4 if smoke else None]:
            yield "scenario", r["tag"], i, r
    for kind in ("kmmlu", "checks"):
        for j, r in enumerate(data[kind][: 3 if smoke else None]):
            yield kind, str(j), 0, r


def request(row, *, draft, fixed):
    ids = row["ids"]
    if fingerprint(ids) != row["ids_sha256"]:
        raise ValueError("Changed prompt")
    payload = {
        "model": "local",
        "prompt": ids,
        "max_tokens": row["n"],
        "temperature": 0.0,
        "stream": False,
        "return_token_ids": True,
        "draft": draft,
        "ignore_eos": fixed,
    }
    req = urllib.request.Request(
        ROOT + "/v1/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    start = time.perf_counter_ns()
    with OPENER.open(req, timeout=600) as response:
        raw = json.load(response)
    elapsed = (time.perf_counter_ns() - start) / 1e6
    u = raw["usage"]
    s = raw["tensorfold"]
    out = s["token_ids"]
    cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    if (
        len(out) != u["completion_tokens"]
        or u["prompt_tokens"] != len(ids)
        or s.get("cached", cached) != 0
        or cached != 0
    ):
        raise ValueError("Token counts or nonzero prefix reuse")
    return {
        "ids_sha256": row["ids_sha256"],
        "prompt_tokens": len(ids),
        "tokens": out,
        "output_tokens": len(out),
        "stop": raw["choices"][0]["finish_reason"],
        "total_ms": elapsed,
        "stats": {k: s[k] for k in FIELDS if k in s},
    }


def measure(path, smoke, draft):
    deck = json.loads(Path("/inputs.json").read_text())
    if fingerprint(deck) != DECK:
        raise ValueError("Unrecognized input suite")
    records = {"config": config(), "draft": draft, "smoke": smoke, "records": []}
    with service(path.with_suffix(".log")):
        for key, row in deck["cases"].items():
            w = request(row, draft=draft, fixed=True)
            print("warmup", key, w["stats"])
        for i, (scope, key, rep, row) in enumerate(schedule(deck, smoke)):
            item = request(row, draft=draft, fixed=scope == "fixed")
            records["records"].append(dict(scope=scope, key=key, rep=rep, **item))
            if scope not in ("kmmlu", "checks") or i % 40 == 0:
                print(
                    scope, key, rep, item["output_tokens"], item["stop"], item["stats"]
                )
    path.write_text(json.dumps(records, allow_nan=False))
    print("finished", len(records["records"]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=["bare", "df2"])
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    name = a.mode + ("-smoke" if a.smoke else "")
    measure(Path("/out") / (name + ".json"), a.smoke, a.mode == "df2")
