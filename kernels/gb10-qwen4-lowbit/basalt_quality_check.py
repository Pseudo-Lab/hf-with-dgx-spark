"""Recompute the public distribution scores and paired conversation intervals offline."""

import argparse
import json
import math
import random
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import basalt_reference as suite
import compact_mtp_check as controls
import evidence as ev
import lane_model_check as lane
import retrieval_check
import search_check

PROFILES = ("reference", "lossless-plus", "ring-mid", "channel4", "packed2", "packed3")
FOLDER = ev.OUT.parent / "basalt-quality"
META_KEYS = (
    "index",
    "tokens",
    "answers",
    "entries",
    "targets",
    "reference_nll",
    "input",
)
LEDGER = "dba12721a57e7364105747b48988271578c2cf1b25afa4e77faf600550ef8cad"
SOURCES = (
    lane.SOURCES
    | controls.SOURCES
    | {
        "basalt_reference.py",
        "basalt_score.py",
        "basalt_quality_check.py",
        "basalt_quality_run.py",
        "wiki_trace.py",
        "context_run.py",
    }
)
SAMPLES = 2048


@lru_cache(maxsize=2)
def tables(folder, git):
    return lane.references(folder, git)


@lru_cache(maxsize=12)
def target(folder, profile, git):
    ev.check(profile in PROFILES, "Unknown model")
    if profile in PROFILES[:2]:
        ref = ev.read(folder / "lowbit" / "reference.json")
        ev.validate(ref, ref)
        return ref, None, None
    if profile in PROFILES[-2:]:
        bits = int(profile[-1])
        refs = tables(folder, git)
        anchor = ev.read(folder / "lane-model" / f"model{bits}.json")
        lane.audit(anchor, refs, git, bits)
        return refs[0], refs[3], anchor
    args = SimpleNamespace(
        panel=folder / "holdout",
        records=folder / "lowbit",
        parity=folder / "parity-model",
        micro=folder / "microscale",
        git=git,
    )
    ref, _, _, source = controls.references(args, profile)
    ev.sha(source)
    return ref, source, None


def payload(d, anchor, profile):
    if anchor is None:
        ev.check("matrices" not in d and "sample" not in d, "Unexpected signed data")
        return
    ev.check(
        d["sample"] == anchor["sample"] and len(d["matrices"]) == 80,
        "Wrong calibration-free tables",
    )
    for actual, prior in zip(d["matrices"], anchor["matrices"], strict=True):
        ev.check(
            all(actual[k] == prior[k] for k in ("input", "layer", "side", "canonical"))
            and set(actual["stores"]) == {profile}
            and actual["stores"][profile]["sha256"]
            == prior["stores"][profile]["sha256"],
            "Changed compact expert weights",
        )


def reference(rows):
    ledger = [{k: r[k] for k in META_KEYS} for r in rows]
    d = suite.manifest(ledger)
    ev.check(
        len(rows) == 410
        and d["ledger"] == LEDGER
        and d["targets"] == 201447
        and abs(d["reference_nll"] - 32543.884897640724) < 1e-8,
        "Wrong conversation selection or target positions",
    )
    return d


def validate_row(row, profile):
    ev.sha(row["bf16"])
    n = row["answers"]
    ev.check(
        all(
            type(row[k]) is int
            for k in ("top1", "top1_with_ties", "below_floor", "target_recovered")
        )
        and 0 <= row["top1"] <= row["top1_with_ties"] <= n
        and 0 <= row["below_floor"] <= row["entries"]
        and 0 <= row["target_recovered"] <= min(row["targets"], row["below_floor"]),
        "Wrong next-token accounting",
    )
    ev.check(
        all(
            type(row[k]) is float and math.isfinite(row[k])
            for k in ("nll", "kl_sum", "direct_kl_sum")
        )
        and row["nll"] >= 0
        and row["direct_kl_sum"] >= -0.0001 * n,
        "Invalid divergence or loss",
    )
    if profile in PROFILES[-2:]:
        tag = f"lane{profile[-1]}5_batch"
        ev.check(
            row["lanes"] == {"lane_jobs": 40, tag + "_up": 40, tag + "_down": 40},
            "Unexpected projection",
        )
    else:
        ev.check(not row["lanes"], "Unexpected signed kernels")


def audit(d, inputs, profile, git):
    ref, source, anchor = target(inputs, profile, git)
    retrieval_check.provenance(d, ref, SOURCES, git, builds=search_check.BUILDS)
    ev.check(
        d["source"] == source
        and d["profile"] == profile
        and d["suite"] == suite.META
        and len({v["kernel"]["commit"] for v in d["build"].values()}) == 1
        and 0 < d["peak"] < 110 * 2**30,
        "Different model or build",
    )
    payload(d, anchor, profile)
    rows = d["scores"]
    meta = reference(rows)
    for row in rows:
        validate_row(row, profile)
    return meta


def totals(rows):
    return tuple(
        sum(r[k] for r in rows)
        for k in (
            "answers",
            "targets",
            "top1",
            "kl_sum",
            "direct_kl_sum",
            "nll",
            "reference_nll",
        )
    )


def metrics(s):
    n, h, agree, kl, direct, loss, prior = s
    return {
        "agreement": agree / n,
        "kl": kl / n,
        "no_floor": direct / n,
        "ppl_ratio": math.exp((loss - prior) / h),
    }


def aggregate(rows):
    result = metrics(totals(rows))
    return result | {
        k: sum(r[k] for r in rows)
        for k in (
            "top1",
            "top1_with_ties",
            "below_floor",
            "target_recovered",
            "targets",
            "answers",
            "entries",
            "tokens",
        )
    }


def quantiles(values):
    rank = sorted(values)
    return [rank[int((len(rank) - 1) * p)] for p in (0.025, 0.975)]


def report(all_rows):
    meta = reference(all_rows["reference"])
    for r in all_rows.values():
        ev.check(reference(r) == meta, "Mismatched reference")
    modes = tuple(all_rows)
    bf = all_rows["reference"]
    # Resample entire conversations. All model variants get the exact
    # same draw. Recompute the token-weighted ratios for every draw.
    result = {}
    for tag, rows in all_rows.items():
        changed = [
            r["index"] for r, b in zip(rows, bf, strict=True) if r["bf16"] != b["bf16"]
        ]
        result[tag] = aggregate(rows) | {"different_from_local_bf16": changed}
    draws = {tag: [] for tag in modes}
    points = {tag: [totals([r]) for r in seq] for tag, seq in all_rows.items()}
    rng = random.Random(814)
    for _ in range(SAMPLES):
        chosen = rng.choices(range(len(bf)), k=len(bf))
        for tag, values in points.items():
            s = [sum(col) for col in zip(*(values[i] for i in chosen), strict=True)]
            draws[tag].append(metrics(s))
    for tag, series in draws.items():
        result[tag]["interval"] = {
            k: quantiles([r[k] for r in series]) for k in series[0]
        }
    contrasts = []
    for left, right in (
        ("reference", "ring-mid"),
        ("reference", "channel4"),
        ("ring-mid", "channel4"),
        ("ring-mid", "packed2"),
        ("ring-mid", "packed3"),
        ("packed2", "packed3"),
    ):
        contrasts.append(
            {
                "base": left,
                "candidate": right,
                "delta": {
                    k: {
                        "mean": result[right][k] - result[left][k],
                        "interval": quantiles(
                            [
                                b[k] - a[k]
                                for a, b in zip(draws[left], draws[right], strict=True)
                            ]
                        ),
                    }
                    for k in draws[left][0]
                },
            }
        )
    return {"public": meta, "draws": SAMPLES, "models": result, "contrasts": contrasts}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=FOLDER)
    p.add_argument("--inputs", type=Path, default=FOLDER.parent)
    p.add_argument("--write", action="store_true")
    p.add_argument("--git", action="store_true")
    p.add_argument("--only", choices=PROFILES)
    a = p.parse_args()
    rows = {}
    for name in PROFILES if a.only is None else [a.only]:
        data = ev.read(a.folder / (name + ".json"))
        audit(data, a.inputs, name, a.git)
        rows[name] = data["scores"]
        print(name, aggregate(rows[name]))
    if a.only:
        return
    value = report(rows)
    path = a.folder / "summary.json"
    if a.write:
        path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    ev.check(value == ev.read(path), "Changed public quality summary")


if __name__ == "__main__":
    main()
