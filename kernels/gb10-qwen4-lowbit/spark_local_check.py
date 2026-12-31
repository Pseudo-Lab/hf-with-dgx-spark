"""Recheck twelve in-process batch rounds derived from the public code workload."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median

import evidence as ev
import gpuwerk32_check as other
import packed_queue_check as queue
import retrieval_check
import search_check
import spark_fidelity_check as fidelity
import spark_receipts as s

OUT = s.DEST.parent / "spark-local"
LIMIT = 256
LEVELS = (1, 2, 4, 8)
PROFILES = ("ring-mid", "channel4", fidelity.REF, fidelity.EXACT)
SOURCES = (
    other.SOURCES
    | fidelity.SOURCES
    | {"gpuwerk32_check.py", "spark_local_check.py", "spark_local_run.py"}
)
TARGET = "qwen4-35b-a3b-theapathy-flux-v133"


def waves():
    start = 0
    for width in LEVELS:
        for trial in (1, 2, 3):
            yield width, trial, slice(start, start + width)
            start += width


def requests(repo):
    raw = s.asset(repo, "prompts.json", s.PROMPTS, s.RIG)
    for width, trial, _ in waves():
        for j in range(1, width + 1):
            name = f"1.1.0:{s.DEFAULT}:concurrency:code:{width}:{trial}:{j}"
            nonce = hashlib.sha256(name.encode()).hexdigest()[:32]
            yield (
                width,
                trial,
                j,
                [
                    {"role": "system", "content": raw["system"]},
                    {
                        "role": "user",
                        "content": "Request nonce: "
                        + nonce
                        + "\n\n"
                        + raw["workloads"]["code"],
                    },
                ],
            )


def encode(tok, repo):
    work = []
    meta = []
    for width, trial, j, items in requests(repo):
        x = tok.apply_chat_template(
            items,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            add_generation_prompt=True,
            reasoning_effort="low",
        )
        ids = x.input_ids[0].tolist()
        ev.check(
            x.input_ids.shape == (1, len(ids)) and bool((x.attention_mask == 1).all()),
            "No padding",
        )
        meta.append(
            {
                "width": width,
                "round": trial,
                "index": j,
                "length": len(ids),
                "ids": hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
            }
        )
        work.append(x)
    return meta, work


def peers():
    return {v["id"]: v for v in s.frozen()["runs"] if s.primary(v)}


def lengths(row):
    return [
        n for width in LEVELS for n in row["concurrency"][str(width)]["input_tokens"]
    ]


STAMP = "d7cbf7e17e1ca9655aff6274e690dc0d4b990cf17655aa9512fa95312e79bc8e"


def manifest(meta):
    ev.check(
        len(meta) == 45
        and ev.fingerprint(meta) == STAMP
        and len({v["ids"] for v in meta}) == 45,
        "Different prompts, nonce, tokenizer, order or template",
    )
    observed = [x["length"] for x in meta]
    rows = peers()
    ev.check(
        TARGET in rows
        and len(rows) == 16
        and all(lengths(x) == observed for x in rows.values()),
        "Different published stream lengths",
    )
    for n, t, index in waves():
        for j, d in enumerate(meta[index], 1):
            ev.check(
                (d["width"], d["round"], d["index"]) == (n, t, j), "Different wave"
            )
            ev.sha(d["ids"])


def settings(profile):
    ev.check(profile in PROFILES, "Unknown local model")
    if profile == fidelity.REF:
        return {}
    return {**fidelity.settings(profile), "capacity": 2048}


def proof(meta, row):
    n = row["tokens"]
    ev.check(
        type(n) is int
        and 1 <= n <= LIMIT
        and type(row["eos"]) is bool
        and (n == LIMIT or row["eos"]),
        "Missing end of answer",
    )
    ev.sha(row["logits"])
    ev.sha(row["output"])
    return ev.cache_size(row["cache"], meta["length"] + n - 1)


def times(timing, rows):
    elapsed = timing["ns"]
    events = timing["events"]
    ev.check(
        type(elapsed) is int
        and elapsed > 0
        and timing["steps"] == max(r["tokens"] for r in rows) - 1
        and len(events) == len(rows),
        "Invalid batch timing",
    )
    for j, (a, r) in enumerate(zip(events, rows, strict=True)):
        n = r["tokens"]
        ev.check(
            a["slot"] == j
            and a["first_step"] == 0
            and a["last_step"] == n - 1
            and a["tokens"] == n
            and a["output"] == r["output"],
            "Changed timed output, slot or step",
        )
        start, first, last = [a[k] for k in ("start_ns", "first_ns", "last_ns")]
        ev.check(
            all(type(v) is int for v in (start, first, last))
            and 0 <= start <= first <= last <= elapsed
            and first > 0
            and (n == 1) == (first == last),
            "Invalid time of first or last token",
        )
    ev.check(
        len({v["first_ns"] for v in events}) == 1, "Incomplete simultaneous admission"
    )


def audit(d, profile, refs, git):
    retrieval_check.provenance(d, refs[0], SOURCES, git, builds=search_check.BUILDS)
    manifest(d["inputs"])
    native = profile == fidelity.REF
    ev.check(
        d["profile"] == profile
        and d["checkpoint"] == refs[3]
        and d["control"] == ev.fingerprint(refs[0 if native else 1]["traces"])
        and d["prompts"] == s.PROMPTS
        and d["comparison"] == s.DEFAULT
        and d["rig"] == s.RIG
        and d["settings"] == settings(profile)
        and d["limit"] == LIMIT
        and d["effort"] == "low"
        and d["greedy"] is True
        and d["draft"] is False
        and len({b["kernel"]["commit"] for b in d["build"].values()}) == 1,
        "Changed source or configuration",
    )
    size = sum(proof(m, v) for m, v in zip(d["inputs"], d["serial"], strict=True))
    if native:
        ev.check(not d["rounds"], "Unmeasured Transformers concurrency")
        return size
    for (n, t, i), trial in zip(waves(), d["rounds"], strict=True):
        rows = d["serial"][i]
        ev.check(
            (trial["width"], trial["round"]) == (n, t)
            and trial["proof"] == rows
            and trial["group"] == n
            and trial["steps"] == [[j, 0, v["tokens"] - 1] for j, v in enumerate(rows)],
            "Changed batch logits, cache, tokens or order",
        )
        times(trial["timed"], rows)
    return size


def summary(d):
    rates = {}
    for n in LEVELS:
        rows = [q["timed"] for q in d["rounds"] if q["width"] == n]
        events = [x for t in rows for x in t["events"]]
        count = [sum(x["tokens"] for x in t["events"]) for t in rows]
        speed = [k * 1e9 / t["ns"] for k, t in zip(count, rows, strict=True)]
        rates[str(n)] = {
            "rates": speed,
            "median": median(speed),
            "pooled": sum(count) * 1e9 / sum(t["ns"] for t in rows),
            "tokens": sum(count),
            "first_s": median(x["first_ns"] for x in events) / 1e9,
        }
    return rates


def compare(d, original):
    ev.check(d["inputs"] == original["inputs"], "Different code prompts")
    if d["profile"] == fidelity.EXACT:
        ev.check(d["serial"] == original["serial"], "Different native BF16 response")
    return {
        "same_ids": sum(
            x["output"] == y["output"]
            for x, y in zip(d["serial"], original["serial"], strict=True)
        ),
        "tokens": sum(v["tokens"] for v in d["serial"]),
        "logits": sum(v["tokens"] * ev.V for v in d["serial"]),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    queue.args(p)
    p.add_argument("folder", type=Path, nargs="?", default=OUT)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    p.add_argument("--profile", choices=PROFILES)
    a = p.parse_args()
    table = {}
    native = ev.read(a.folder / "reference.json") if not a.profile else None
    for name in (a.profile,) if a.profile else PROFILES:
        d = ev.read(a.folder / (name + ".json"))
        size = audit(d, name, fidelity.reference(a, name), a.git)
        levels = summary(d) if name != fidelity.REF else {}
        table[name] = {"levels": levels, "cache_elements": size}
        if native is not None:
            table[name].update(compare(d, native))
        print(name, size, [round(x["median"], 3) for x in levels.values()])
    if a.profile:
        return
    out = a.folder / "summary.json"
    data = s.pack(table)
    if a.write:
        out.write_bytes(data)
    ev.check(out.read_bytes() == data, "Stale local throughput report")


if __name__ == "__main__":
    main()
