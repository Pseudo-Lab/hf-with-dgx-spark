"""Compare the 40-layer adaptive prompt scheduler with the verified direct path."""

import argparse
import json
from pathlib import Path

import evidence as ev
import lane_model_check as model

OUT = ev.OUT.parent / "lane-prompt"
SOURCES = model.SOURCES | {"lane_prompt_check.py", "lane_prompt_run.py"}
ORDER = ["direct", "grouped", "grouped", "direct"]
STREAM = ["grouped", "stream", "stream", "grouped"]
REPS = 2


def anchor(inputs, refs, git, bits):
    old = ev.read(inputs / f"lane-model/model{bits}.json")
    model.audit(old, refs, git, bits)
    return old


def payload(d, old, bits):
    tag = f"packed{bits}"
    for a, b in zip(d["matrices"], old["matrices"], strict=True):
        ev.check(
            a["canonical"] == b["canonical"]
            and a["stores"][tag]["sha256"] == b["stores"][tag]["sha256"],
            "Different adaptive expert payload",
        )


def sequence(bits, name, case):
    direct = model.calls(f"packed{bits}")
    ev.check(name in ORDER + STREAM and case in ev.CASES, "Unknown run")
    if name == "direct":
        return direct * ((ev.CASES[case][0] + 127) // 128)
    return ["lane_jobs", f"lane{bits}5_batch_up", f"lane{bits}5_batch_down"] * 40


def stamp(keys):
    return [len(keys), ev.fingerprint(keys)]


def decode(tag, mode):
    jobs = model.calls(tag)
    return (
        [key.replace("5_", "5_stream_") for key in jobs] if mode == "stream" else jobs
    )


def validate(d, old, bits, *, stream=False):
    ref = old["passes"][1]
    ev.check(
        ref["mode"] == f"packed{bits}"
        and d["anchor"] == old["verified"]
        and [x["mode"] for x in d["passes"]] == (STREAM if stream else ORDER),
        "Changed comparison order or baseline",
    )
    payload(d, old, bits)
    tag = f"packed{bits}"
    for ix, x in enumerate(d["passes"]):
        ev.check(
            x["inputs"] == ref["inputs"]
            and x["target_bytes"] == model.size(tag)
            and x["decode"] == stamp(decode(tag, x["mode"]))
            and x["prefill"]
            == {k: stamp(sequence(bits, x["mode"], k)) for k in ev.CASES}
            and x["traces"] == ev.fingerprint(ref["traces"])
            and x["answers"] == (ev.fingerprint(ref["answers"]) if ix < 2 else None)
            and len(x["runs"]) == 2 * REPS,
            "Incomplete calls or changed traces, answers or storage",
        )
        for i in range(0, len(x["runs"]), 2):
            model.base.timing(x["runs"][i : i + 2], ref["traces"])


def metrics(runs):
    return {
        "both": model.base.rates([a for run in runs for a in run.values()]),
        **{k: model.base.rates([x[k] for x in runs]) for k in ev.CASES},
    }


def summary(d, *, stream=False, arms_order=None):
    a, b = arms_order if arms_order is not None else (STREAM if stream else ORDER)[:2]
    arms = {m: [p["runs"] for p in d["passes"] if p["mode"] == m] for m in (a, b)}
    rates = {m: metrics([x for rs in v for x in rs]) for m, v in arms.items()}
    pairs = [(metrics(a), metrics(b)) for a, b in zip(*arms.values(), strict=True)]
    ratios = {}
    for k in rates[a]:
        prior = rates[a][k]
        now = rates[b][k]
        ratios[k] = {
            "first": prior["first_ms"] / now["first_ms"],
            "all": now["all"] / prior["all"],
            "decode": now["decode"] / prior["decode"],
            "first_pairs": [a[k]["first_ms"] / b[k]["first_ms"] for a, b in pairs],
            "all_pairs": [b[k]["all"] / a[k]["all"] for a, b in pairs],
            **(
                {"decode_pairs": [y[k]["decode"] / x[k]["decode"] for x, y in pairs]}
                if stream
                else {}
            ),
        }
    return {"rates": rates, "speedup": ratios}


def audit(d, refs, old, git, bits, *, stream=False):
    conversion = model.checks(d, refs, git, bits, SOURCES, compact_only=True)
    validate(d, old, bits, stream=stream)
    return {"conversion": conversion, "peak": d["peak"], **summary(d, stream=stream)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", nargs="?", type=Path)
    p.add_argument("--stream", action="store_true")
    p.add_argument("--inputs", type=Path, default=OUT.parent)
    p.add_argument("--bits", type=int, choices=(2, 3))
    p.add_argument("--write", action="store_true")
    p.add_argument("--git", action="store_true")
    a = p.parse_args()
    if a.folder is None:
        a.folder = OUT.with_name("lane-stream") if a.stream else OUT
    refs = model.references(a.inputs, a.git)
    for b in [a.bits] if a.bits else (2, 3):
        old = anchor(a.inputs, refs, a.git, b)
        result = audit(
            ev.read(a.folder / f"prompt{b}.json"), refs, old, a.git, b, stream=a.stream
        )
        dst = a.folder / f"summary{b}.json"
        if a.write:
            dst.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        ev.check(ev.read(dst) == result, "Stale prompt timing")
        print(b, result["speedup"]["both"])


if __name__ == "__main__":
    main()
