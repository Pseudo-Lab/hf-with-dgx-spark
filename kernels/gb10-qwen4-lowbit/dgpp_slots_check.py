"""Check isolation of eight templated user messages in two physical slot orders."""

import argparse
import json
import statistics
from pathlib import Path

import dgpp_qwen as peer
import evidence as ev
import retrieval_check
import search_check
import slot_order_check as previous

N = 256
WIDTH = 8
DEPTH = 3
NATIVE, DENSE, W3 = PROFILES = previous.PROFILES
WATCH = (1, 64, 128, 192, 256)
REQUESTS = {
    "request0": [
        75,
        "63a2f2845fa37f77c014a3033f18b0cd78f24424e8047f50edd4fcda01906823",
    ],
    "request1": [
        72,
        "48b16c549054e081306f10e93bcaf293244c48624681fdbafea1f0c884c57675",
    ],
    "request2": [
        79,
        "d127f205469010c9a1cdd1ba31a08071c9eba0597d05d58098de97dedbb26552",
    ],
    "request3": [
        75,
        "7921e29994d884bcc5f1a569c39366f1dbf358c38848cb7ea6cc968b140db192",
    ],
    "request4": [
        73,
        "53b215c45f1ee1ee799ca3d12fe0edb1b50ca31eaaf2c339c026683d854b7a1a",
    ],
    "request5": [
        77,
        "8577e1586a1cdd37c6ab85fe1269b88f516d2d167e7cb2f0080c67ac625bfe1c",
    ],
    "request6": [
        69,
        "d5480962f5932273f4c7f4db948abcf2690241bbabae83ed4f8734011e61f354",
    ],
    "request7": [
        76,
        "522a68bafad3e6860760dcd6607255ce99f7fe9ad1fa84122cd6e15c74e22b2e",
    ],
}
TARGET = "request0"
ORDER = (0, 1, 1, 0)
SOURCE = previous.SOURCE | {"dgpp_qwen.py", "dgpp_slots_check.py", "dgpp_slots_run.py"}
OUT = ev.OUT.parent / "dgpp-slots"


def config(profile, inputs):
    ev.check(profile in PROFILES, "Unknown weights")
    ref = ev.read(inputs / "dgpp.json")
    record = ref["records"]
    ev.check(
        peer.audit(record) == ref["analysis"]
        and record["local"]
        == [{"tokens": n, "sha256": h} for n, h in REQUESTS.values()],
        "Unexpected peer inputs",
    )
    cfg = {
        "greedy": True,
        "seed": 42,
        "mask_eos": False,
        "tokens": N,
        "peer": peer.MEASURE,
        "template": record["template"],
        "tokenizer": record["tokenizer"],
        "input": peer.EXPECTED,
        "user_only": True,
        "thinking": False,
    }
    if profile != NATIVE:
        spec = previous.cohorts.setup(profile, WIDTH, True, False)
        ev.check(spec["deep"] == DEPTH, "Draft changed")
        cfg.update(
            {
                "capacity": spec["capacity"],
                "depth": DEPTH,
                "bits": spec["bits"],
                "settings": spec["settings"] | {"screen_head": False, "screen_bits": 5},
                "shared_qo": True,
                "shared_routes": True,
                "bf16_tiles": profile == DENSE,
            }
        )
    return cfg


def proof(row, key):
    return previous.check_proof(row, key, REQUESTS, N, WATCH)


def schedule(rows):
    return previous.check_commits(rows, N, WIDTH, DEPTH + 1)


def order(j):
    ev.check(type(j) is int and j in (0, 1), "Invalid assignment")
    keys = list(REQUESTS)
    return keys[::-1] if j else keys


def check_slot(row, j, control):
    keys = order(j)
    ev.check(row["slots"] == keys and len(row["proofs"]) == WIDTH, "Wrong slot order")
    paths = schedule(row["commits"])
    for k, item in zip(keys, row["proofs"], strict=True):
        proof(item, k)
        ev.check(
            ev.fingerprint(item) == ev.fingerprint(control[k]),
            "Slot result differs from serial",
        )
    return dict(zip(keys, paths, strict=True))


def timing(rows, serial, replays):
    times = []
    ev.check(len(rows) == len(ORDER), "Incomplete timing")
    for r, i in zip(rows, ORDER, strict=True):
        keys = order(i)
        ev.check(
            r["slots"] == keys
            and type(r["ns"]) is int
            and 0 < r["ns"] < 10**12
            and r["commits"] == replays[i]["commits"]
            and r["outputs"] == [serial[k]["output"] for k in keys],
            "Changed timed replay",
        )
        times.append(r["ns"] / 1e9)
    count = WIDTH * N
    return {
        "seconds": times,
        "tokens_per_s": count * len(ORDER) / sum(times),
        "median": statistics.median(count / t for t in times),
    }


def audit(d, profile, inputs, git):
    anchor = previous.spark.gold(inputs, "w3-shared")
    retrieval_check.provenance(d, anchor, SOURCE, git, builds=search_check.BUILDS)
    ev.check(
        d["profile"] == profile
        and d["config"] == config(profile, inputs)
        and d["weights"] == (anchor["source"] if profile == W3 else ev.REVISION)
        and type(d["peak"]) is int
        and 0 < d["peak"] < 95 << 30
        and len({m["kernel"]["commit"] for m in d["build"].values()}) == 1,
        "Incompatible control",
    )
    solo = d["serial"]
    ev.check(
        set(solo) == ({TARGET} if profile == NATIVE else set(REQUESTS)),
        "Incomplete serial results",
    )
    size = sum(proof(v, k) for k, v in solo.items())
    main = solo[TARGET]
    out = {
        "target": ev.fingerprint(main),
        "target_cache": proof(main, TARGET),
        "target_text": main["text"],
        "target_end": main["eos"][:1],
        "target_id": main["output"],
        "peak": d["peak"],
    }
    if profile == NATIVE:
        ev.check(
            not set(d).intersection({"runs", "graph", "timings"}),
            "Expected Transformers only",
        )
        return out
    previous.cohorts.capture(d["graph"], profile, WIDTH, "deep")
    plays = d["runs"]
    ev.check(len(plays) == 2, "Expected two assignments")
    history = [check_slot(row, i, solo) for i, row in enumerate(plays)]
    counts = [len(v["commits"]) for v in plays]
    return out | {
        "peers": len(solo),
        "positions": 2 * N * WIDTH,
        "logits": 2 * N * WIDTH * ev.V,
        "cache": 2 * size,
        "ends": {k: v["eos"][:1] for k, v in solo.items()},
        "longest": counts,
        "same_schedule": history[0] == history[1],
        "target_steps": [len(h[TARGET]) for h in history],
        "timings": timing(d["timings"], solo, plays),
    }


def summarize(folder, inputs, git):
    rows = {k: ev.read(folder / (k + ".json")) for k in PROFILES}
    ev.check(
        len({ev.fingerprint([r["build"], r["sources"]]) for r in rows.values()}) == 1,
        "Different driver",
    )
    results = {k: audit(r, k, inputs, git) for k, r in rows.items()}
    ev.check(
        results[DENSE]["target"] == results[NATIVE]["target"], "Native control mismatch"
    )
    return {
        "profiles": results,
        "commit": rows[NATIVE]["build"][ev.HERE.name]["kernel"]["commit"],
        "same_ids": results[DENSE]["target_id"] == results[W3]["target_id"],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=OUT)
    p.add_argument("--inputs", type=Path, default=ev.OUT.parent)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    out = summarize(a.folder, a.inputs, a.git)
    path = a.folder / "summary.json"
    if a.write:
        path.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    ev.check(ev.read(path) == out, "Changed isolation report")
    print(out["commit"], out["same_ids"])
