"""Recompute C1 and C4 context results. Keep languages, clocks and targets separate."""

import argparse
import json
from pathlib import Path
from statistics import median

import compact_mtp_check as common
import context_trials as peer
import dash_check as dash
import evidence as ev
import retrieval_check
import search_check

SOURCES = (
    common.SOURCES
    | dash.SOURCES
    | {
        "context_trials.py",
        "context_run.py",
        "context_check.py",
        "public_local.py",
        "public_original.py",
    }
)
META = "ae12f956edee27cbe1dd164710899fecf52a9216c6ad9f5d75670b1b892cd18f"
REFERENCE = "reference"
DENSE = "lossless-plus"
PACKED = "channel4"
PROFILES = (REFERENCE, DENSE, PACKED)
BANDS = {"short": range(4), "long": range(4, 12)}


def storage(profile):
    ev.check(profile in PROFILES, "Unknown weight policy")
    return {
        REFERENCE: "transformers-bf16",
        DENSE: "rust-lossless-host-grams",
        PACKED: "channel4-cache",
    }[profile]


def capacity(band):
    ev.check(band in BANDS, "Unknown context range")
    return 2048 if band == "short" else 32768


def policy(profile):
    ev.check(profile in (DENSE, PACKED), "Unexpected target")
    return {
        "wide_suffix": True,
        "rust_shortlist": True,
        "thresholds": [0.33, 0.60] if profile == PACKED else None,
        "ko_prefix": 65536 if profile == PACKED else None,
    }


def plan(band, profile):
    ev.check(profile in PROFILES, "Wrong profile")
    n = 1 if profile == REFERENCE else 3
    keys = list(BANDS[band])
    return [keys if i % 2 == 0 else keys[::-1] for i in range(n)]


def inputs(meta):
    ev.check(peer.digest(meta) == META, "Changed text or token IDs")
    for i, x in zip(peer.MEASURED, meta, strict=True):
        ev.check(
            x["tokens"] == peer.LENGTHS[i]
            and x["corpus"] == peer.corpus(i)
            and x["index"] == i
            and x["tokens"] + peer.LIMIT - 1
            <= capacity("short" if i in BANDS["short"] else "long"),
            "Incorrect prompt length or order",
        )
        ev.sha(x["text_sha256"])
        ev.sha(x["ids_sha256"])


def verify_output(ref, i):
    n = ref["tokens"]
    ev.check(
        type(n) is int
        and 2 <= n <= peer.LIMIT
        and type(ref["eos"]) is bool
        and (ref["eos"] or n == peer.LIMIT),
        "Incomplete generation",
    )
    ev.sha(ref["output"])
    ev.sha(ref["logits"])
    elements = ev.cache_size(ref["cache"], peer.LENGTHS[i] + n - 1)
    return n, elements


def proofs(rows, band, expected):
    total = state = 0
    for i, x in zip(BANDS[band], rows, strict=True):
        n, c = verify_output(x, i)
        total += n
        state += c
    if expected is not None:
        ev.check(
            ev.fingerprint(rows) == ev.fingerprint(expected),
            "Changed IDs, logits, termination or state",
        )
    return {"tokens": total, "logits": total * ev.V, "cache": state}


def sample(row, ref, i, method):
    n = ref["tokens"]
    width = 4 if method == "batch" else 1
    first, last, total = [row[x + "_ns"] for x in ("first", "last", "total")]
    cache = None if method == "reference" else ev.fingerprint(ref["cache"])
    ev.check(
        row["index"] == i
        and type(row["index"]) is int
        and row["width"] == width
        and type(row["width"]) is int
        and row["output"] == ref["output"]
        and type(row["tokens"]) is int
        and row["tokens"] == n
        and row["cache"] == cache
        and all(type(x) is int for x in (first, last, total))
        and 0 < first < last <= total,
        "Changed output or invalid timer",
    )
    if method == "series":
        dash.events(row["events"], n, peer.LIMIT, method)
        count = row["series_blocks"]
        ev.check(
            type(count) is int and 0 <= count <= sum(v[0] == 15 for v in row["events"]),
            "Invalid copy count",
        )
    else:
        ev.check(
            row["events"] == [] and "series_blocks" not in row, "Unexpected proposal"
        )
    return {
        "wall_tps": width * n * 1e9 / total,
        "ttft_s": first / 1e9,
        "decode_tps": (n - 1) * 1e9 / (last - first),
        "wall_s": total / 1e9,
    }


def aggregate(runs, proof, band, profile, method):
    ev.check(
        method == ("reference" if profile == REFERENCE else "series")
        or (method == "batch" and band == "short" and profile != REFERENCE),
        "Wrong inference mode",
    )
    by = {i: [] for i in BANDS[band]}
    expected = dict(zip(BANDS[band], proof, strict=True))
    histories = {}
    for run, indices in zip(runs, plan(band, profile), strict=True):
        for row, i in zip(run, indices, strict=True):
            by[i].append(sample(row, expected[i], i, method))
            history = (row["events"], row.get("series_blocks"))
            ev.check(
                histories.setdefault(i, history) == history,
                "Different proposal history",
            )
    result = []
    for i, values in by.items():
        n = expected[i]["tokens"]
        item = {
            "index": i,
            "tokens": n,
            "eos": expected[i]["eos"],
            "repetitions": len(values),
        }
        for name in values[0]:
            a = [v[name] for v in values]
            item[name] = median(a)
            if name == "wall_tps":
                item["range"] = [min(a), max(a)]
        if method == "series":
            item["decisions"] = dash.events(histories[i][0], n, peer.LIMIT, method)
        result.append(item)
    return result


def identities(a, profile):
    ref = ev.read(a.records / "reference.json")
    ev.validate(ref, ref)
    if profile != PACKED:
        return ref, ref, None
    _, target, _, sha = common.references(a, profile)
    return ref, target, sha


def validate(data, a, profile, band, stock, reference):
    inputs(data["prompts"])
    base, ctrl, sha = identities(a, profile)
    retrieval_check.provenance(data, base, SOURCES, a.git, builds=search_check.BUILDS)
    native = profile == REFERENCE
    batch = not native and band == "short"
    ev.check(
        data["profile"] == profile
        and data["storage"] == storage(profile)
        and data["band"] == band
        and data["capacity"] == capacity(band)
        and data["cache"] == sha
        and data["target"] == ev.fingerprint(ctrl["traces"])
        and data["upstream"] == peer.digest(peer.audit(stock))
        and data["baseline"] == (None if native else reference["verified"])
        and data["generation_limit"] == peer.LIMIT
        and data["thinking"] is False
        and type(data["peak"]) is int
        and data["peak"] > 0,
        "Changed execution identity",
    )
    if native:
        ev.check(
            data["draft"] is None
            and data["settings"] is None
            and data["control"] is None
            and data["prefill_bytes"] == 0,
            "Unexpected custom execution",
        )
        expected = None
    else:
        cfg = policy(profile)
        expected = reference["proof"] if profile == DENSE else data["control"]
        ev.check(
            data["settings"] == common.settings(profile, "rust")
            and data["draft"]
            == {
                "configuration": cfg,
                "layout": common.layout(cfg["ko_prefix"]),
                "layers": 4,
            }
            and data["prefill_bytes"] == common.greedy_check.RESIDENT,
            "Changed proposal or verifier",
        )
        if profile == DENSE:
            ev.check(data["control"] is None, "Expected the native baseline")
        else:
            ev.check(isinstance(expected, list), "Missing direct quantized target")
            proofs(expected, band, None)
    verified = proofs(data["proof"], band, expected)
    rates = aggregate(
        data["runs"], data["proof"], band, profile, "reference" if native else "series"
    )
    if batch:
        plus = data["four"]
        ev.check(
            plus["group"] == 4
            and plus["width"] == 4
            and plus["draft"] is None
            and plus["prefill_bytes"] == common.greedy_check.RESIDENT
            and plus["settings"] == data["settings"],
            "Wrong batch setup",
        )
        for slot in plus["proof"]:
            proofs(slot, band, data["proof"])
        ev.check(len(plus["proof"]) == 4, "Missing batch lane")
        combined = aggregate(plus["runs"], data["proof"], band, profile, "batch")
    else:
        ev.check(data["four"] is None, "Unplanned batch")
        combined = None
    return {"proof": verified, "single": rates, "batch": combined}


def contrasts(stats, stock):
    by = {(r["index"], r["width"]): r for r in peer.audit(stock)["stock"]}
    rows = []
    for profile in PROFILES:
        for key, width in (("single", 1), ("batch", 4)):
            for r in stats[profile][key] or ():
                comparator = by[r["index"], width]
                full = r["tokens"] == peer.LIMIT
                rows.append(
                    {
                        "profile": profile,
                        "index": r["index"],
                        "width": width,
                        "complete_length": full,
                        "tokens": r["tokens"],
                        "upstream_thermal": comparator["thermal_batches"],
                        "wall_ratio": r["wall_tps"] / comparator["wall_tps"]
                        if full
                        else None,
                        "per_request_decode_ratio": r["decode_tps"]
                        / comparator["decode_tps"]
                        if full
                        else None,
                    }
                )
    return rows


def name(band, profile):
    ev.check(band in BANDS and profile in PROFILES, "Unknown experiment")
    return f"{band}-{profile}.json"


def review(a, band):
    stock = peer.audit(ev.read(a.folder / "tensorfold.json"))
    docs = {p: ev.read(a.folder / name(band, p)) for p in PROFILES}
    stats = {p: validate(docs[p], a, p, band, stock, docs[REFERENCE]) for p in PROFILES}
    subset = list(BANDS[band])
    same = [
        i
        for i, u, v in zip(
            subset, docs[REFERENCE]["proof"], docs[PACKED]["proof"], strict=True
        )
        if u["output"] == v["output"]
    ]
    return {
        "measurements": stats,
        "comparison": contrasts(stats, stock),
        "same_as_original": same,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=peer.OUT)
    p.add_argument("--band", choices=BANDS, default="short")
    p.add_argument("--write", action="store_true")
    common.q.args(p)
    p.add_argument("--git", action="store_true")
    a = p.parse_args()
    result = review(a, a.band)
    dst = a.folder / (a.band + "-comparison.json")
    if a.write:
        dst.write_text(
            json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
        )
    ev.check(
        ev.fingerprint(result) == ev.fingerprint(ev.read(dst)),
        "Changed context summary",
    )
    for profile, s in result["measurements"].items():
        print(profile, s["proof"])
        for mode in ("single", "batch"):
            for item in s[mode] or ():
                print(
                    mode,
                    item["index"],
                    item["tokens"],
                    *[round(item[k], 3) for k in ("ttft_s", "wall_tps", "decode_tps")],
                )


if __name__ == "__main__":
    main()
