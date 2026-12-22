"""Recompute the GDN paired comparison. A raw directory enables full logit replay."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median

from probes import CASES

NAMES = ("fla-1", "atlas-1", "atlas-2", "fla-2")
SIZES = (512, 2048, 8192)
IDS = dict(
    zip(
        SIZES,
        [
            "4c16947ecfee818129cb3b69d013d5eca5ba68e136b4cc6b9949550ae75e9828",
            "a4daf03bdeac263b4702282b0a19be9377e0b514a836555ee9af823a076108da",
            "820d1ee7ac93f97106b005773f49e299def448342a7a64bac7b39bfdd0dcd0a6",
        ],
        strict=True,
    )
)
ATLAS = "7f064fcd95d78738918f1f52894699e6566249c3"
FLA = "14c59d36abbf3a0762d10ea79f0d796bbfc436e2"
MODEL = "7ac669b8fb476ba926491e3d1c39f9330d68dbed"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def load(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def path_check(arm, trace, step=False, steps=1):
    def count(rev, fn):
        return sum(
            v
            for k, v in trace.items()
            if k.startswith(rev + "/") and k.endswith("#" + fn)
        )

    actual = (
        count(ATLAS, "_gdn_run"),
        count(FLA, "chunk_gated_delta_rule"),
        count(FLA, "fused_recurrent_gated_delta_rule"),
    )
    expected = (24, 0, 0) if arm == "atlas" else (0, 0, 24) if step else (0, 24, 0)
    check(actual == tuple(steps * n for n in expected), "Unconfirmed call path")


def validate(run, arm):
    check(
        run["revision"] == MODEL
        and run["arm"] == arm
        and run["merged"] is True
        and run["adapter_tensors"] == 400
        and run["parameters"]["count"] == 427
        and run["parameters"]["elements"] == 8953803264
        and run["parameters"]["bytes"] >= 2 * 8953803264
        and len(bytes.fromhex(run["parameters"]["sha256"])) == 32
        and run["mapping"] == {"mapped": ATLAS, "removed": arm == "fla"}
        and run["release_sources"]
        == {
            "transformers/integrations/hub_kernels.py": "17a15a6cede97e3189bdd5e1549b251c781decee",
            "transformers/models/qwen3_5/modeling_qwen3_5.py": "55a9db3ec23325e18ded5013f94321a41a627beb",
        }
        and run["sm"] == [12, 1]
        and run["gpu"] == "NVIDIA GB10"
        and run["versions"]
        == {
            "torch": "2.12.1+cu130",
            "triton": "3.7.1",
            "transformers": "5.27.1",
            "kernels": "0.19.1",
            "peft": "0.22.0",
            "accelerate": "1.16.0",
            "huggingface-hub": "2.7.0",
        }
        and run["artifacts"] == run["sources"]["builds.json"],
        "Wrong setup",
    )
    for name in [
        "measure.py",
        "calls.py",
        "probes.py",
        "checkpoint.py",
        "checkpoint.json",
        "hub_builds.py",
        "builds.json",
        "signals.json",
    ]:
        check(run["sources"][name] == sha(Path(__file__).with_name(name)), name)
    expected = {}
    for n, row in zip(SIZES, run["samples"], strict=True):
        check(
            row["length"] == n
            and row["input"] == IDS[n]
            and type(row["same_as_unmeasured_trace"]) is bool
            and len(row["ns"]) == len(row["hashes"]) == 5
            and all(len(bytes.fromhex(h)) == 32 for h in row["hashes"])
            and row["hashes"][-1] == row["last"]["sha256"]
            and len(bytes.fromhex(row["trace_sha256"])) == 32
            and row["same_as_unmeasured_trace"]
            == (row["trace_sha256"] == row["last"]["sha256"])
            and all(type(t) is int and t > 0 for t in row["ns"]),
            "Wrong time series",
        )
        path_check(arm, row["trace"])
        expected[f"prefill-{n}"] = row["last"]
    signals = load(Path(__file__).with_name("signals.json"))
    t = run["decode"]
    check(
        t["input"] == run["samples"][0]["input"]
        and t["suffix"] == signals["suffix"]
        and t["steps"] == 16
        and t["layers"] == [528] * 32
        and len(t["ns"]) == len(t["hashes"]) == 5
        and all(type(x) is int and x > 0 for x in t["ns"])
        and all(len(bytes.fromhex(d)) == 32 for d in t["hashes"]),
        "Invalid forced decode",
    )
    path_check(arm, t["trace"], True, 16)
    expected["forced-528"] = t["last"]
    for j, row in zip(range(512, 517), run["cache"], strict=True):
        check(row["length"] == j and row["layers"] == [j] * 32, "Wrong state length")
        path_check(arm, row["trace"], j != 512)
        expected[f"cache-{j}"] = row["cached"]
        expected[f"full-{j}"] = row["recomputed"]
    check(
        len(run["greedy"]) == 8 and all(0 <= v < 248320 for v in run["greedy"]),
        "Wrong decode",
    )
    for r, (k, _, _, labels, target), signal in zip(
        run["decisions"], CASES, signals["prompts"], strict=True
    ):
        path_check(arm, r["trace"])
        p = r["p"]
        check(
            r["kind"] == k
            and all(r[field] == signal[field] for field in ("kind", "input", "length"))
            and len(p) == len(labels)
            and all(0 <= v <= 1 for v in p)
            and abs(sum(p) - 1) < 1e-5
            and r["expected"] == target
            and r["top1"] == p.index(max(p)),
            "Wrong decision",
        )
    for item in expected.values():
        check(
            item["values"] == 248320
            and 0 <= item["top1"] < 248320
            and len(bytes.fromhex(item["sha256"])) == 32,
            "Wrong vocab",
        )
    return expected


def distributions(a, b):
    import torch

    check(a.dtype == b.dtype and a.shape == b.shape, "Different logits layout")
    mismatch = (
        (a.contiguous().view(torch.uint8) != b.contiguous().view(torch.uint8))
        .view(a.numel(), -1)
        .any(dim=1)
    )
    x = a.double()
    y = b.double()
    p = x.log_softmax(dim=-1)
    q = y.log_softmax(dim=-1)
    return {
        "changed": int(mismatch.sum()),
        "dtype": str(a.dtype),
        "max_abs": float((x - y).abs().max()),
        "mean_abs": float((x - y).abs().mean()),
        "kl": float((p.exp() * (p - q)).sum()),
        "top1_same": int(x.argmax()) == int(y.argmax()),
        "overlap20": len(
            set(x.topk(20).indices.tolist()) & set(y.topk(20).indices.tolist())
        ),
    }


def score_logits(raw, expected):
    import torch
    from safetensors.torch import load_file

    torch.set_num_threads(1)
    tensors = {}
    for name, registry in expected.items():
        f = tensors[name] = load_file(raw / (name + ".safetensors"))
        check(set(f) == set(registry), "Wrong tensors")
        for key, meta in registry.items():
            t = f[key]
            h = hashlib.sha256(
                t.contiguous().view(torch.uint8).numpy().tobytes()
            ).hexdigest()
            check(
                list(t.shape) == [248320]
                and h == meta["sha256"]
                and bool(torch.isfinite(t).all())
                and t.argmax().item() == meta["top1"],
                "Changed logits",
            )
    out = {}
    for i in (1, 2):
        atlas, fla = (tensors[f"{arm}-{i}"] for arm in ("atlas", "fla"))
        out[f"atlas-fla-{i}"] = {k: distributions(atlas[k], fla[k]) for k in atlas}
    for name, t in tensors.items():
        out[name] = {
            str(n): distributions(t[f"cache-{n}"], t[f"full-{n}"])
            for n in range(512, 517)
        }
    return out


def summary(folder, raw):
    runs = {k: load(folder / (k + ".json")) for k in NAMES}
    maps = {k: validate(r, k.split("-")[0]) for k, r in runs.items()}
    first = runs[NAMES[0]]
    for r in runs.values():
        for k in (
            "versions",
            "driver",
            "sources",
            "arch",
            "python",
            "device",
            "cuda",
            "parameters",
        ):
            check(r[k] == first[k], f"Mixed setups: {k}")
        for k in ("decisions", "samples"):
            check(
                [x["input"] for x in r[k]] == [x["input"] for x in first[k]],
                "Different inputs",
            )
        check(
            r["decode"]["suffix"] == first["decode"]["suffix"],
            "Different continuations",
        )
    timings = {}
    for j, n in enumerate((*SIZES, "forced16")):
        med = [
            median((r["decode"] if n == "forced16" else r["samples"][j])["ns"])
            for r in runs.values()
        ]
        f1, a1, a2, f2 = med
        timings[str(n)] = {
            "medians": med,
            "atlas_ms": (a1 + a2) / 2e6,
            "fla_ms": (f1 + f2) / 2e6,
            "reduction_pct": 100 * (1 - (f1 + f2) / (a1 + a2)),
            "paired_pct": [100 * (1 - f1 / a1), 100 * (1 - f2 / a2)],
        }
    pairs = []
    for i in (1, 2):
        a, b = (runs[f"{arm}-{i}"] for arm in ("atlas", "fla"))
        dx = [
            max(abs(p - q) for p, q in zip(u["p"], v["p"], strict=True))
            for u, v in zip(a["decisions"], b["decisions"], strict=True)
        ]
        flips = [
            j
            for j, (u, v) in enumerate(zip(a["decisions"], b["decisions"], strict=True))
            if u["top1"] != v["top1"]
        ]
        pairs.append(
            {
                "max_probability_change": max(dx),
                "median_probability_change": median(dx),
                "changed_choices": flips,
                "greedy_equal": a["greedy"] == b["greedy"],
            }
        )
    d = {
        "order": list(NAMES),
        "trace_matches": {
            k: {
                "prefills": sum(x["same_as_unmeasured_trace"] for x in r["samples"]),
                "all_prefills": sum(
                    h == x["trace_sha256"] for x in r["samples"] for h in x["hashes"]
                ),
                "forced": sum(
                    h == r["decode"]["last"]["sha256"] for h in r["decode"]["hashes"]
                ),
            }
            for k, r in runs.items()
        },
        "repeated_logits": {
            arm: sum(
                row["sha256"] == maps[arm + "-2"][key]["sha256"]
                for key, row in maps[arm + "-1"].items()
            )
            for arm in ("fla", "atlas")
        },
        "records": {k: sha(folder / (k + ".json")) for k in NAMES},
        "timings": timings,
        "pairs": pairs,
        "correct": {
            k: sum(x["expected"] == x["top1"] for x in r["decisions"])
            for k, r in runs.items()
        },
    }
    file = folder / "logits.json"
    if raw:
        values = score_logits(raw, maps)
        if not file.exists():
            dump(file, values)
        check(load(file) == values, "Different distributions")
    d["logits"] = sha(file)
    table = load(file)
    for i in (1, 2):
        a, b = (maps[f"{arm}-{i}"] for arm in ("atlas", "fla"))
        rows = table[f"atlas-fla-{i}"]
        check(
            set(rows) == set(a)
            and all(
                r["top1_same"] == (a[k]["top1"] == b[k]["top1"])
                and (r["changed"] == 0) == (a[k]["sha256"] == b[k]["sha256"])
                for k, r in rows.items()
            ),
            "Different argmax",
        )
    for name, entries in maps.items():
        for j in range(512, 517):
            match = entries[f"cache-{j}"]["top1"] == entries[f"full-{j}"]["top1"]
            identical = (
                entries[f"cache-{j}"]["sha256"] == entries[f"full-{j}"]["sha256"]
            )
            check(
                table[name][str(j)]["top1_same"] == match
                and (table[name][str(j)]["changed"] == 0) == identical,
                "Wrong cache comparison",
            )
    for group in table.values():
        for rec in group.values():
            check(
                type(rec["changed"]) is int
                and 0 <= rec["changed"] <= 248320
                and rec["dtype"] in ("torch.bfloat16", "torch.float32")
                and (rec["changed"] > 0 or rec["max_abs"] == 0.0)
                and 0 <= rec["overlap20"] <= 20
                and 0 <= rec["mean_abs"] <= rec["max_abs"] < math.inf
                and -1e-10 <= rec["kl"] < math.inf,
                "Invalid distribution",
            )
    return d


def dump(path, data):
    with path.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False, sort_keys=True)
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--raw", type=Path)
    args = parser.parse_args()
    result = summary(args.folder, args.raw)
    dest = args.folder / "summary.json"
    if args.raw and not dest.exists():
        dump(dest, result)
    check(load(dest) == result, "Wrong summary")
    print(json.dumps(result["timings"]))
