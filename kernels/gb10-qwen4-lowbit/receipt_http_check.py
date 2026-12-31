"""Verify each complete HTTP delivery and recompute matching client-side denominators."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import raw_http_check as http
import receipt_inputs as inputs
import receipt_source as src
import retrieval_check
import search_check
from receipt_source import ev

SOURCE = http.SOURCE | {
    "receipt_source.py",
    "receipt_inputs.py",
    "receipt_http_run.py",
    "receipt_http_check.py",
}
LIMIT = 128
SCHEDULE = [list(src.IDS[i:] + src.IDS[:i]) for i in range(len(src.IDS))]
KEYS = ("output_tps", "wall_tps", "mean_first_ms")


def config(profile):
    cfg = http.config(profile, "one")
    if profile != http.NATIVE:
        cfg["capacity"] = 2048
        cfg["settings"]["screen_head"] = False
        cfg["settings"].pop("screen_bits", None)
    return cfg


def controls(root, git, profile):
    opts = SimpleNamespace(
        records=root / "lowbit",
        panel=root / "holdout",
        parity=root / "parity-model",
        micro=root / "microscale",
        git=git,
    )
    return http.identity(opts, profile)


def meta(items, external):
    ev.check(ev.fingerprint(items) == inputs.PIN, "Different prompt tokens or order")
    for q, u in zip(items, external["inputs"], strict=True):
        ev.check(
            q
            == {
                "count": u["tokens"],
                "ids": q["ids"],
                **{k: u[k] for k in ("name", "client", "text")},
            },
            "Different prompt source",
        )
        ev.sha(q["ids"])


def aggregate(rows):
    """Count all output IDs above both elapsed times, including the first ID."""
    count = sum(r["usage"]["completion_tokens"] for r in rows)
    duration = sum(r["elapsed"] for r in rows)
    first = sum(r["chunks"][0] for r in rows)
    ev.check(0 < first < duration, "Wrong stream times")
    return {
        "requests": len(rows),
        "tokens": count,
        "output_tps": count * 1e9 / (duration - first),
        "wall_tps": count * 1e9 / duration,
        "mean_first_ms": first / 1e6 / len(rows),
        "remaining_tps": (count - len(rows)) * 1e9 / (duration - first),
    }


def deliveries(runs, items, proof):
    ev.check(len(runs) == len(SCHEDULE), "Wrong repetitions")
    prompts = {q["name"]: q for q in items}
    groups = {k: [] for k in src.IDS}
    all_rows = []
    rounds = []
    seen = {}
    for rotation, expected in zip(runs, SCHEDULE, strict=True):
        ev.check([r["name"] for r in rotation] == expected, "Wrong order")
        rows = []
        for r in rotation:
            name = r["name"]
            ev.check(len(r["clients"]) == 1, "One client required")
            row = r["clients"][0]
            http.observe(row, prompts[name], proof[name], r["wall"])
            ev.check(
                seen.setdefault(name, row["decoded"]) == row["decoded"],
                "Nondeterministic text",
            )
            rows.append(row)
            groups[name].append(row)
        all_rows.extend(rows)
        rounds.append(aggregate(rows))
    return {
        "all": aggregate(all_rows),
        "rounds": rounds,
        "cases": {k: aggregate(v) for k, v in groups.items()},
    }


def check(d, root, git, profile, external, reference=None):
    base, target, cache = controls(root, git, profile)
    retrieval_check.provenance(d, base, SOURCE, git, builds=search_check.BUILDS)
    meta(d["inputs"], external)
    ev.check(
        d["profile"] == profile
        and d["cache"] == cache
        and d["traces"] == ev.fingerprint(target["traces"])
        and d["revision"] == target["revision"]
        and d["config"] == config(profile)
        and d["limit"] == http.LIMIT == LIMIT
        and d["tokenizer"] == inputs.localai_inputs.TOKENIZER
        and d["receipt"] == src.PIN
        and len({v["kernel"]["commit"] for v in d["build"].values()}) == 1
        and http.integer(d["peak"]),
        "Wrong execution or reference",
    )
    pairs = d["measurements"]
    ev.check(
        list(pairs) == (["native"] if profile == http.NATIVE else ["direct", "mtp7"]),
        "Unexpected comparison",
    )
    out = {}
    if profile == http.DENSE:
        ev.check(
            reference is not None
            and reference["profile"] == http.NATIVE
            and d["baseline"] == reference["verified"],
            "Missing native baseline",
        )
        control = reference["measurements"]["native"]
    else:
        ev.check(d["baseline"] is None, "Unexpected reference")
        control = next(iter(pairs.values()))
    for arm, pair in pairs.items():
        ev.check(
            list(pair["proof"]) == list(src.IDS) and pair["proof"] == control["proof"],
            "Changed IDs, logits or cache",
        )
        rates = deliveries(pair["runs"], d["inputs"], pair["proof"])
        ev.check(
            [r["clients"][0]["text"] for rr in pair["runs"] for r in rr]
            == [r["clients"][0]["text"] for rr in control["runs"] for r in rr],
            "Changed visible text",
        )
        n = sum(q["tokens"] for q in pair["proof"].values())
        ev.check(n * len(SCHEDULE) == rates["all"]["tokens"], "Wrong number of tokens")
        out[arm] = rates | {
            "proof_tokens": n,
            "proof_logits": n * ev.V,
            "ended": [q["eos"] for q in pair["proof"].values()],
        }
    return out


def summary(folder, root, git):
    external = src.load(folder)
    ref = ev.read(folder / (http.NATIVE + ".json"))
    out = {"external": src.report(external)["head"]["greedy"]}
    for profile in http.PROFILES:
        d = ev.read(folder / (profile + ".json"))
        out[profile] = check(d, root, git, profile, external, ref)
        ev.check(
            d["build"] == ref["build"] and d["sources"] == ref["sources"],
            "Mixed builds",
        )
        for x in out[profile].values():
            v = x["all"]
            x["relative_to_stock"] = {
                k: v[k] / out[http.NATIVE]["native"]["all"][k] for k in KEYS
            }
            if x["proof_tokens"] == out["external"]["tokens"]:
                x["relative_to_external"] = {k: v[k] / out["external"][k] for k in KEYS}
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=src.OUT)
    p.add_argument("--inputs", type=Path, default=ev.OUT.parent)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    out = summary(a.folder, a.inputs, a.git)
    path = a.folder / "summary.json"
    if a.write:
        with path.open("x") as f:
            json.dump(out, f, indent=2, allow_nan=False)
            f.write("\n")
    ev.check(out == ev.read(path), "Wrong HTTP summary")
    for key in http.PROFILES:
        for arm, m in out[key].items():
            print(key, arm, m["all"])
