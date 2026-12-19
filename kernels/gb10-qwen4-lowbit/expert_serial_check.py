"""Compare three quantized Qwen4 targets with matched single-request MTP settings."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import compact_mtp_check as mtp
import evidence as ev
import expert_cache_check as cache
import expert_model_check as model
import holdout
import retrieval_check
import search_check

OUT = ev.OUT.parent / "expert-serial"
PROFILES = ("channel4", "expert4", "expert35")
ORDER = PROFILES + PROFILES[::-1]
SOURCES = (
    cache.SOURCES | mtp.SOURCES | {"expert_serial_run.py", "expert_serial_check.py"}
)


def references(inputs, profile, git):
    if profile == "channel4":
        args = SimpleNamespace(
            panel=inputs / "holdout",
            records=inputs / "lowbit",
            parity=inputs / "parity-model",
            micro=inputs / "microscale",
            git=git,
        )
        return mtp.references(args, profile)
    ev.check(profile in model.PROFILES, "Unknown target")
    refs = model.references(inputs, git)
    folder = inputs / "expert-widths"
    model.summary(folder, refs, profile, git)
    control = cache.target(refs, folder, profile, git)
    q = cache.summary(
        inputs / "expert-cache", refs, profile, control, cache.stock(inputs), git
    )
    return (
        refs["ref"],
        control,
        ev.read(folder / profile / "selected.json"),
        q["source"],
    )


def verify(d, i, refs, git):
    ref, ctrl, answers, sha = refs
    retrieval_check.provenance(d, ref, SOURCES, git, builds=search_check.BUILDS)
    ev.check(
        type(d["slot"]) is int
        and d["slot"] == i
        and 0 <= i < len(ORDER)
        and d["profile"] == ORDER[i]
        and d["config"] == cache.CONFIG
        and d["inputs"] == holdout.INPUT_SHA
        and d["answers"] == answers["verified"]
        and d["control"] == ev.fingerprint(ctrl)
        and d["cache"] == sha
        and d["checked"] == sha
        and d["prefix"] == mtp.LARGE
        and d["capacity"] == 2048
        and d["depth"] == 7
        and d["bits"] == mtp.expert_check.PACK
        and type(d["load_ns"]) is int
        and d["load_ns"] > 0
        and (d["collected"] is (i < len(PROFILES)))
        and len({v["kernel"]["commit"] for v in d["build"].values()}) == 1,
        "Changed single-request target, order or control",
    )
    item = d["run"]
    mtp.account(item, cache.CONFIG, "subset", ctrl, prefix=mtp.LARGE)
    return mtp.rust.detail(
        {"full": d["proof"], "timed": item["timed"]},
        answers["results"],
        wide=True,
        screened=False,
    )


def report(folder, inputs, git):
    rows = [ev.read(folder / f"{i}.json") for i in range(len(ORDER))]
    ev.check(
        all(x["build"] == rows[0]["build"] for x in rows), "Different kernel builds"
    )
    summary = {}
    series = {}
    for i, profile in enumerate(PROFILES):
        refs = references(inputs, profile, git)
        j = len(rows) - 1 - i
        first, second = rows[i], rows[j]
        a, b = (verify(rows[k], k, refs, git) for k in (i, j))
        ev.check(
            first["proof"] == second["proof"]
            and first["run"]["traces"] == second["run"]["traces"],
            "Changed scored responses",
        )
        x, y = first["run"]["timed"], second["run"]["timed"]
        labels = refs[2]["results"]
        clock = [
            (p["total_ns"] + q["total_ns"]) / 2e6 for p, q in zip(x, y, strict=True)
        ]
        series[profile] = (labels, clock)
        summary[profile] = {
            "hashes": [first["verified"], second["verified"]],
            "fp32_logits": ev.V * sum(t["length"] for t in labels),
            "timings": [a["rates"]["all"], b["rates"]["all"]],
            "pooled": mtp.rust.rates(x + y, labels * 2),
            "peak": max(first["run"]["peak"], second["run"]["peak"]),
            "setup": [r["run"]["setup_ns"] for r in (first, second)],
            "load": [r["load_ns"] for r in (first, second)],
        }
    return summary, series


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", nargs="?", type=Path, default=OUT)
    p.add_argument("--inputs", type=Path, default=ev.OUT.parent)
    p.add_argument("--write", action="store_true")
    p.add_argument("--git", action="store_true")
    a = p.parse_args()
    data, _ = report(a.folder, a.inputs, a.git)
    raw = json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n"
    path = a.folder / "summary.json"
    if a.write:
        path.write_text(raw)
    ev.check(path.read_text() == raw, "Changed serial timings")
    for k, row in data.items():
        print(k, row["pooled"]["all"])


if __name__ == "__main__":
    main()
