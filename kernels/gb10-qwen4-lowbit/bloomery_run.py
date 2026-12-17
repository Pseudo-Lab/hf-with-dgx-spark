"""Use a private, local-only bloomery release with integer input and output IDs."""

import http.client
import json
import math
import os
import socket
import subprocess
import tempfile
import time
from contextlib import contextmanager
from functools import partial
from pathlib import Path

import bloomery_check as check
import bloomery_draft as draft
import engines
import evidence as ev
import external_eval
import peer_eval as peer

HOST = "127.0.0.1"


def request(row, settings):
    return {"prompt": row["ids"], "n_predict": row["n"], **settings["sampling"]}


def clock(ns):
    ev.check(
        type(ns) in (int, float) and math.isfinite(ns) and ns >= 0,
        "Invalid server timing",
    )
    return round(ns * 1e6)


def parse(result, mode, row, elapsed, first):
    t = result["timings"]
    ids = result["tokens"]
    sampling = result["generation_settings"]
    ev.check(
        t["n_ctx"] == check.settings(mode)["context"]
        and all(
            sampling[k] == check.settings(mode)["sampling"][k]
            for k in ("seed", "temperature", "repeat_penalty")
        ),
        "Changed context or decoding policy",
    )
    ev.check(
        result["prompt"] == row["ids"]
        and result["stop"] is True
        and result["truncated"] is False
        and result["stopped_word"] is False
        and result["tokens_evaluated"] == len(row["ids"]) == t["prompt_n"]
        and result["tokens_predicted"] == len(ids) == t["predicted_n"],
        "Changed prompt or incomplete ID stream",
    )
    sample = {"ids_sha256": row["ids_sha256"], "output": ids, "total_ms": elapsed / 1e6}
    external_eval.check(row, sample)
    ev.check(
        (result["stopped_eos"] is True and result["stopped_limit"] is False)
        or (result["stopped_eos"] is False and result["stopped_limit"] is True),
        "Unexpected termination",
    )
    info = {
        "ids_sha256": row["ids_sha256"],
        "prompt_tokens": t["prompt_n"],
        "output_tokens": len(ids),
        "output_sha256": engines.digest(ids),
        "eos": ids[-1] in engines.STOPS,
        "stopped": "eos" if result["stopped_eos"] else "limit",
        "total_ns": elapsed,
        "first_event_ns": first,
        "prefill_ns": clock(t["prompt_ms"]),
        "decode_ns": clock(t["predicted_ms"]),
        "cache_n": t["cache_n"],
        "drafted": t.get("draft_n", 0),
        "accepted": t.get("draft_n_accepted", 0),
        "draft_off": t.get("draft_off"),
    }
    check.meter(info, mode, row, row["n"])
    return sample, info


def events(response, start):
    first = None
    for line in response:
        if not line.startswith(b"data:"):
            continue
        b = line[5:].strip()
        if b == b"[DONE]":
            break
        stamp = time.perf_counter_ns() - start
        data = json.loads(b)
        if "prompt_progress" in data:
            continue
        if first is None:
            first = stamp
        if data.get("stop") is True:
            return data, stamp, first
        ev.check(data.get("stop") is False, "Unexpected server event")
    raise ValueError("No final completion event")


def generate(port, settings, row):
    body = json.dumps(request(row, settings)).encode()
    conn = http.client.HTTPConnection(HOST, port, timeout=90)
    try:
        start = time.perf_counter_ns()
        conn.request(
            "POST", settings["endpoint"], body, {"Content-Type": "application/json"}
        )
        response = conn.getresponse()
        ev.check(
            response.status == 200, "Completion HTTP status " + str(response.status)
        )
        data, elapsed, first = events(response, start)
        return parse(data, settings["mode"], row, elapsed, first)
    finally:
        conn.close()


def wait(port, proc, start):
    while proc.poll() is None and time.perf_counter_ns() - start < 180_000_000_000:
        conn = http.client.HTTPConnection(HOST, port, timeout=3)
        try:
            conn.request("GET", "/health")
            if conn.getresponse().status == 200:
                return time.perf_counter_ns() - start
        except OSError:
            pass
        finally:
            conn.close()
        time.sleep(0.25)
    raise RuntimeError("Server startup failed. Inspect the private log.")


def model_flags(target, last_id):
    path = str(target.resolve())
    if last_id is None:
        return ["-m", path], {}
    # The standalone qwen38 seat reads a local checkpoint by environment.
    # Only the unmodified, multi-architecture release accepts -m.
    ev.check(last_id in ("batch", "step"), "Unknown diagnostic condition")
    return [], {"KREW_Q4_LAST_ID": last_id, "BLOOMERY_REF_MODEL": path}


@contextmanager
def session(a, *, last_id=None):
    cfg = check.settings(a.mode)
    with socket.socket() as sk:
        sk.bind((HOST, 0))
        port = sk.getsockname()[1]
    model, extra = model_flags(a.target, last_id)
    cmd = [
        str(a.bin.resolve()),
        *model,
        "--host",
        HOST,
        "--port",
        str(port),
        "--ctx-size",
        str(cfg["context"]),
        "--parallel",
        str(cfg["parallel"]),
        "--cache-ram",
        str(cfg["cache_ram"]),
    ]
    env = {k: os.environ[k] for k in ("PATH", "LD_LIBRARY_PATH") if k in os.environ}
    env.update(
        CUDA_VISIBLE_DEVICES="0",
        HF_HUB_OFFLINE="1",
        BLOOMERY_RESIDENCY=cfg["residency"],
        BLOOMERY_DRAFT=cfg["draft_mode"],
    )
    env.update(extra)
    if a.mode == "df":
        env["BLOOMERY_DSPARK_MODEL"] = str(a.draft.resolve())
    with (
        tempfile.TemporaryDirectory(dir=a.private) as work,
        (a.private / (a.mode + ".log")).open("wb") as log,
    ):
        env["HOME"] = str(Path(work).resolve())
        start = time.perf_counter_ns()
        with subprocess.Popen(
            cmd,
            env=env,
            cwd=work,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
        ) as proc:
            try:
                yield wait(port, proc, start), partial(generate, port, cfg)
            finally:
                proc.terminate()
                try:
                    proc.wait(10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


def setup(a):
    cfg = check.settings(a.mode)
    ev.check(
        draft.hash_file(a.bin) == cfg["build"]["serve_sha256"], "Different executable"
    )
    return weights(a, cfg)


def weights(a, cfg):
    files = cfg["files"]
    ev.check(
        {k for k in files if k.endswith(".safetensors")}
        == {f.name for f in a.target.glob("*.safetensors")},
        "Unexpected shards",
    )
    for name, (n, sha) in files.items():
        f = a.target / name
        ev.check(
            f.stat().st_size == n and draft.hash_file(f) == sha,
            "Changed target file " + name,
        )
    if a.mode == "df":
        ev.check(
            [a.draft.stat().st_size, draft.hash_file(a.draft)] == check.Q8,
            "Different proposal weights",
        )
    return cfg


if __name__ == "__main__":
    peer.collect(
        peer.args(__doc__, check.MODES),
        engine="bloomery",
        check=check,
        setup=setup,
        session=session,
    )
