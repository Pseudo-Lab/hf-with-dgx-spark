"""Audit local community runs, summarize like-for-like intervals and recheck grades."""

import argparse
import csv
import hashlib
import io
import json
import math
import re
from pathlib import Path
from statistics import mean, median

import engines
import evidence as ev
import footprint
import public_suite as suite
import quick_suite
import summarize

HERE = ev.HERE
OUT = ev.OUT.parent / "community"
GGML = "3491e7cd686ae33d406931faf76db98fc6cb9c06"
CPP = "84bfd4ac407f18f337ba0ec67afac53b8b383d81"
MANIFEST = HERE / "fixtures/gguf.json"
MODES = {
    "gguf-q2": ("Q2_K", None, 0),
    "gguf-q4": ("Q4_K_M", None, 0),
    "gguf-mtp": ("Q4_K_M", "mtp-Qwen4-35B-A3B-Q8_0.gguf", 3),
    "gguf-head": ("Q4_K_M", "mtp-q8-head-q2.gguf", 3),
    "gguf-dflash": ("Q4_K_M", "dflash2-Qwen4-35B-A3B-Q8_0.gguf", 7),
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def totals(index):
    manifest = ev.read(MANIFEST)
    original = index["original"]
    ev.sha(original["index_sha256"])
    sizes = original["elements"]
    ev.check(
        sizes["visual_BF16"] == footprint.VISION
        and sizes["language_model_I64"] == 35
        and sizes["language_model_BF16"] + sizes["lm_head_BF16"] == footprint.TEXT,
        "Text weight count",
    )
    result = {}
    ev.check(
        index["Q2_K"]["importance_metadata"]
        == {
            "dataset": "Qwen4-35B-A3B-calibration-v6.txt",
            "entries_count": 80,
            "chunks_count": 544,
        }
        and index["Q4_K_M"]["importance_metadata"] == {},
        "Inconsistent importance metadata",
    )
    for q in ("Q2_K", "Q4_K_M"):
        item = index[q]
        groups = [row for v in item["groups"].values() for row in v.values()]
        size = sum(r["bytes"] for r in groups)
        disk = sum(v["bytes"] for k, v in manifest.items() if f"-{q}-" in k)
        ev.check(
            item["text_elements"]
            == sum(r["elements"] for r in groups)
            == footprint.TEXT
            and item["payload_bytes"] == size
            and item["disk_bytes"] == disk
            and size < disk
            and sum(r["count"] for r in groups) == item["tensors"]
            and item["bpw"] == 8 * size / footprint.TEXT,
            "Inconsistent GGUF footprint",
        )
        result[q] = {"text_bytes": size, "text_bpw": item["bpw"], "file_bytes": disk}
    return result


def gguf(provenance, mode, *, verify):
    q, draft, _ = MODES[mode]
    names = [f"Qwen4-35B-A3B-{q}-{i:05}-of-00003.gguf" for i in (1, 2, 3)]
    if draft:
        names.append(draft)
    ev.check(
        provenance["inputs"] == names
        and provenance["manifest_sha256"] == sha(MANIFEST)
        and provenance["revision"] == ev.REVISION
        and provenance["device"].startswith("NVIDIA GB10, ")
        and any(CPP[:7] in x for x in provenance["server_version"]),
        "Unpinned GGUF run",
    )
    ev.sha(provenance["server_sha256"])
    programs = provenance["programs"]
    allowed = {
        "community.py",
        "public_suite.py",
        "grading.py",
        "quality.py",
        "benchmark_model.py",
    }
    ev.check(programs.keys() == allowed, "GGUF harness provenance")
    for name, digest in programs.items():
        ev.sha(digest)
        if verify:
            directory = (
                HERE.parent / "gb10-rmsnorm-gated"
                if name in ("quality.py", "benchmark_model.py")
                else HERE
            )
            ev.check(
                summarize.harness_matches(directory / name, digest),
                f"Changed harness {name}",
            )


def validate_mode(row, mode, verify):
    if mode in MODES:
        gguf(row["provenance"], mode, verify=verify)
        _, draft, n = MODES[mode]
        flags = row["flags"]
        ev.check(
            row["llama_cpp"] == CPP
            and row["ggml_org"] == GGML
            and row["output_tokens"] == 128
            and flags[0] == "llama-server"
            and flags[2] == row["provenance"]["inputs"][0]
            and not any("/" in f for f in flags),
            "GGUF run settings",
        )
        for name, value in [
            ("-ngl", "999"),
            ("-fa", "on"),
            ("-np", "1"),
            ("-c", "8192"),
            ("-b", "2048"),
            ("-ub", "2048"),
            ("-cram", "0"),
            ("-t", "6"),
            ("-tb", "10"),
            ("-fit", "off"),
            ("-lzm", "off"),
        ]:
            ev.check(
                flags.count(name) == 1 and flags[flags.index(name) + 1] == value,
                "Server flags",
            )
        ev.check(bool(draft) == ("--spec-type" in flags), "Missing or extra draft")
        if draft:
            ev.check(
                flags[flags.index("-md") + 1] == draft
                and flags[flags.index("--spec-draft-n-max") + 1] == str(n)
                and flags[flags.index("--spec-draft-ngl") + 1] == "999"
                and flags[flags.index("--spec-draft-p-min") + 1]
                == ("0.0" if n == 7 else "0.3")
                and flags[flags.index("--spec-type") + 1]
                == ("draft-dflash2" if n == 7 else "draft-mtp"),
                "Draft settings",
            )
        return
    setup = row["setup"]
    ev.sha(row["workload"])
    ev.sha(row["script_sha256"])
    if verify:
        ev.check(
            row["script_sha256"] == sha(HERE / "engines.py"), "Changed engine driver"
        )
    ev.check(
        row["scorer_sha256"] == sha(HERE / "grading.py"), "Continuation scorer changed"
    )
    ev.check(
        row["gpu"] == "NVIDIA GB10" and mode == f"{setup['engine']}-{setup['depth']}",
        "Engine mismatch",
    )
    ev.check(
        mode in {"hibana-0", "hibana-7", "hibana-fast-12", "vllm-0", "vllm-7"},
        "Unsupported comparison",
    )
    if setup["engine"] == "hibana":
        ev.check(
            setup["revision"] == engines.HTARGET
            and setup["draft"] == (engines.HDRAFT if setup["depth"] else None)
            and setup["version"] == engines.HCOMMIT
            and setup["profile"] == "exact"
            and setup["pool_tokens"] == 16384,
            "Unpinned Hibana",
        )
    elif setup["engine"] == "hibana-fast":
        ev.check(
            setup["revision"] == engines.HTARGET
            and setup["draft"] == engines.HDRAFT
            and setup["version"] == engines.FAST_COMMIT
            and setup["profile"] == "fast"
            and setup["recipe_sha256"] == engines.FAST_RECIPE
            and setup["settings_revision"] == engines.TAPS
            and setup["w3_revision"] == engines.FAST_WEIGHTS
            and setup["w3_manifest"] == engines.FAST_MANIFEST
            and setup["depth"] == 12
            and setup["pool_tokens"] == 16384
            and setup["moe_budget"] == [20, 64]
            and setup["edge_layers"] == 4
            and setup["draft_vocab"] == 98304
            and setup["expert"] == "w3"
            and setup["trunk"] == "nvfp4"
            and setup["ngram"] == "6:15"
            and setup["vision"] is False
            and setup["ssd"] is False,
            "Unpinned W3 or altered routing and acceptance settings",
        )
    elif setup["engine"] == "vllm":
        flags = setup["flags"]
        ev.check(
            setup["image"] == engines.VIMG
            and setup["revision"] == engines.VTARGET
            and setup["taps"] == (engines.TAPS if setup["depth"] else None)
            and setup["files"]
            == {
                name: both[int(bool(setup["depth"]))]
                for name, both in engines.TAP_FILES.items()
            }
            and setup["draft"] == (engines.VDRAFT if setup["depth"] else None)
            and flags["enable_prefix_caching"] is False
            and flags["max_num_seqs"] == 1
            and flags["max_model_len"] == 8192
            and flags["moe_backend"] == "marlin"
            and flags["dtype"] == "bfloat16"
            and flags["seed"] == 741
            and flags["limit_mm_per_prompt"] == {"image": 0, "video": 0}
            and flags.get("speculative_config")
            == (
                {
                    "method": "dflash",
                    "num_speculative_tokens": 7,
                    "model": "/draft/snapshots/" + engines.VDRAFT,
                }
                if setup["depth"]
                else None
            ),
            "Unpinned vLLM",
        )
    else:
        raise ValueError("Unsupported engine")


def common_prefix(a, b):
    return next(
        (i for i, (x, y) in enumerate(zip(a, b, strict=True)) if x != y), len(a)
    )


def fixed(cases, baseline, *, server):
    ev.check(cases.keys() == ev.CASES.keys(), "Missing speed cases")
    result = {}
    for name, case in cases.items():
        ev.check(
            (case["prompt_tokens"], case["ids_sha256"]) == ev.CASES[name],
            "Timed a different prompt",
        )
        samples = case["samples"]
        ev.check(len(samples) == 3, "Missing timed repetitions")
        if server:
            ev.check(case["tokenizer_roundtrip"] is True, "GGUF tokenizer mismatch")
        row = {
            k: ev.describe(samples, k)
            for k in ("prompt_ms", "decode_tok_s", "total_ms")
        }
        first = samples[0]["output"]
        proposed = accepted = 0
        prefixes = []
        for item in samples:
            ev.tokens(item["output"], 128)
            ev.check(
                item["total_ms"] >= 127000 / item["decode_tok_s"] - 1,
                "Inconsistent client time",
            )
            t = item["timings"] if server else item
            if server:
                ev.check(
                    t["cache_n"] == 0
                    and t["prompt_n"] == case["prompt_tokens"]
                    and t["predicted_n"] == 128
                    and t["prompt_ms"] == item["prompt_ms"]
                    and math.isclose(
                        item["decode_tok_s"], 127000 / t["predicted_ms"], rel_tol=1e-7
                    ),
                    "Incorrect decode interval",
                )
            a, b = t.get("draft_n", 0), t.get("draft_n_accepted", 0)
            ev.check(0 <= b <= a and b <= 128, "Invalid proposal counts")
            proposed += a
            accepted += b
            prefixes.append(common_prefix(item["output"], baseline[name]["output"]))
        row.update(
            e2e_tok_s=128000 / row["total_ms"]["median"],
            stable=all(r["output"] == first for r in samples),
            original_common_prefix=prefixes,
            proposed=proposed,
            accepted=accepted,
        )
        result[name] = row
    return result


def quick(data, *, vllm=False):
    """The external runtime may change outputs across repeated requests."""
    ev.check(
        data["source"] == quick_suite.SOURCE
        and data["sha256"] == quick_suite.DIGEST
        and data["cases"].keys() == quick_suite.INPUTS.keys(),
        "Quick protocol",
    )
    result = {}
    for name, rows in data["cases"].items():
        ev.check(len(rows) == 3, "Quick repetitions")
        outputs = [quick_suite.validate(item, name, vllm=vllm) for item in rows]
        result[name] = {
            "stable": len(set(outputs)) == 1,
            "tokens": [r[0] for r in outputs],
            "decode_tok_s": ev.describe(rows, "decode_tok_s"),
            "ttft_ms": ev.describe(rows, "ttft_ms"),
            "e2e_tok_s": median(
                r["output_tokens"] * 1000 / r["total_ms"] for r in rows
            ),
        }
    return result


def public(data, *, vllm=False):
    values = data["samples"]
    ev.check(
        (data["source"], data["sha256"]) == (suite.SOURCE, suite.BENCH_SHA),
        "Public suite source",
    )
    ev.check(
        [s["tag"] for s in values]
        == [f"c1r{r}n{i}" for r in (1, 2) for i in range(12)],
        "Public suite order",
    )
    for s in values:
        ev.check(s.get("cache_n") in (0, None), "Public prefix reuse")
        ev.check(
            s["stop"] == "stop" or s["output_tokens"] == 512,
            "Incomplete public response",
        )
        ev.sha(s["input_sha256"])
        ev.sha(s["ids_sha256"])
        ev.sha(s.get("text_sha256", s.get("output_sha256")))
        ev.check(
            2 <= s["output_tokens"] <= 512 and s["prompt_tokens"] > 0,
            "Public suite length",
        )
        ev.check(s["stop"] in ("stop", "length"), "Public suite stop reason")
        quick_suite.check_time(s, vllm=vllm)
    out = {k: ev.describe(values, k) for k in ("ttft_ms", "decode_tok_s", "total_ms")}
    out.update(
        mean_decode=mean(r["decode_tok_s"] for r in values),
        outputs=sum(r["output_tokens"] for r in values),
        at_limit=sum(r["stop"] == "length" for r in values),
        median_e2e=median(r["output_tokens"] * 1000 / r["total_ms"] for r in values),
        e2e_tok_s=sum(r["output_tokens"] for r in values)
        * 1000
        / sum(r["total_ms"] for r in values),
    )
    return out


def vllm_timing(d):
    """Describe overlap between the front-end and engine-core intervals."""
    samples = list(d["public"]["samples"])
    for rows in d["quick"]["cases"].values():
        samples.extend(rows)
    ev.check(len(samples) == 30, "Incomplete vLLM timing audit")
    excess = [
        s["ttft_ms"]
        + 1000 * (s["output_tokens"] - 1) / s["decode_tok_s"]
        - s["total_ms"]
        for s in samples
    ]
    return {
        "count": len(excess),
        "over_1us": sum(delta > 1e-3 for delta in excess),
        "max_excess_ms": max(excess),
        "min_excess_ms": min(excess),
    }


def draft_effect(control, candidate):
    """Same target and engine. Compare IDs, including unparseable outputs."""
    output = {}
    for name, case in control["cases"].items():
        pairs = list(
            zip(case["samples"], candidate["cases"][name]["samples"], strict=True)
        )
        prefixes = [common_prefix(x["output"], y["output"]) for x, y in pairs]
        output[name] = {"identical": prefixes.count(128), "prefixes": prefixes}
    if "public" in control and "public" in candidate:
        left, right = (v["public"]["samples"] for v in (control, candidate))
        pairs = list(zip(left, right, strict=True))
        ev.check(
            all(
                (a["tag"], a["ids_sha256"]) == (b["tag"], b["ids_sha256"])
                for a, b in pairs
            ),
            "Changed draft inputs",
        )
        if any("output_sha256" in r for r in left + right):
            ev.check(
                all("output_sha256" in r for r in left + right),
                "Partial draft output hashes",
            )
            fields = ("output_sha256", "output_tokens", "stop")
            output["public"] = {
                "identical": sum(all(a[k] == b[k] for k in fields) for a, b in pairs),
                "requests": len(pairs),
            }
    for key in ("answers", "checks"):
        a, b = control["quality"][key], candidate["quality"][key]
        output[key] = {
            "identical": sum(
                x["output"] == y["output"] for x, y in zip(a, b, strict=True)
            ),
            "baseline_correct": sum(x["correct"] for x in a),
            **ev.transitions(a, b),
        }
    return output


def public_pairs(control, candidate):
    """The two request tags of one prompt form one block, not two independent trials."""
    samples = list(zip(control["samples"], candidate["samples"], strict=True))
    ev.check(len(samples) == 24, "Missing public inputs")
    matched = all(
        (a["tag"], a["ids_sha256"], a["prompt_tokens"])
        == (b["tag"], b["ids_sha256"], b["prompt_tokens"])
        for a, b in samples
    )
    if not matched:
        return {"matched": False}
    result = {"matched": True}
    for metric in ("decode_tok_s", "e2e_tok_s"):

        def rate(s, name=metric):
            return (
                s["decode_tok_s"]
                if name == "decode_tok_s"
                else 1000 * s["output_tokens"] / s["total_ms"]
            )

        ratios = [rate(b) / rate(a) for a, b in samples]
        paired = [
            math.sqrt(x * y) for x, y in zip(ratios[:12], ratios[12:], strict=True)
        ]
        # Exact distribution-free interval for the median of twelve independent
        # continuous draws. Here reported as order statistics only, since these
        # are a small, fixed collection of related tasks on one host.
        ranks = sorted(paired)
        result[metric] = {
            "by_prompt": paired,
            "wins": sum(v > 1 for v in paired),
            "median": median(paired),
            "third": ranks[2],
            "tenth": ranks[9],
        }
    result["both_at_limit"] = sum(
        x["output_tokens"] == y["output_tokens"] == 512 for x, y in samples
    )
    return result


def local_rows(controls, raw, previous):
    """Use the same text-only denominator and 128-token time window for KREW."""
    metrics = summarize.collect(controls)
    for profile, entry in metrics.items():
        # Only include the stock reference and runs with actual 32-token answers.
        if profile != "reference" and "leading" not in entry["quality"]:
            continue
        label = "krew-" + profile
        original = ev.read(controls / (profile + ".json"))
        row = footprint.aligned(original["model_bytes"])
        row["cases"] = {}
        for case, values in entry["timing"].items():
            obs = values["128"]
            prefix = common_prefix(
                original["traces"][case]["output"], raw["traces"][case]["output"]
            )
            row["cases"][case] = {
                "prompt_ms": obs["ttft_ms"],
                "decode_tok_s": obs["decode_tok_s"],
                "total_ms": obs["total_ms"],
                "e2e_tok_s": 128000 / obs["total_ms"]["median"],
                "stable": True,
                "original_common_prefix": [prefix] * 3,
            }
        q = entry["quality"]
        row["quality"] = {"kmmlu": q["kmmlu"], "json": q["json"]}
        if "leading" in q:
            row["quality"]["natural"] = q["leading"]
        row["wiki"] = entry["wiki"]
        old = previous.pop("public-" + profile, None)
        if old is not None:
            ev.check(old["text_bytes"] == row["text_bytes"], "Mismatched KREW payload")
            row["public"] = old["public"]
        previous[label] = row


def collect(folder, controls, verify):
    base = ev.read(controls / "reference.json")
    continuations = ev.read(controls / "lossless-plus-answers.json")
    footprint_data = totals(ev.read(folder / "footprint.json"))
    ev.continuations(
        continuations, ev.read(controls / "lossless-plus.json"), continuations
    )
    results = {}
    prompts = {}
    logs = {}
    workload = None
    skip = {"footprint", "summary", "q2-ppl", "q4-ppl"}
    for f in sorted(folder.glob("*.json")):
        name = f.stem
        if name in skip:
            continue
        d = ev.read(f)
        logs[name] = d
        row = {}
        if name.startswith("public-"):
            ev.check(name == "public-" + d["profile"], "Bad local profile name")
            control = ev.read(controls / (d["profile"] + ".json"))
            ev.check(
                d["revision"] == control["revision"] == ev.REVISION
                and d["build"] == control["build"],
                "Different kernel",
            )
            row.update(footprint.aligned(control["model_bytes"]))
        else:
            validate_mode(d, name, verify)
            row["cases"] = fixed(d["cases"], base["traces"], server=name in MODES)
            q = d["quality"]
            row["quality"] = ev.quality(q, base["quality"], external=True)
            row["quality"]["natural"] = ev.continuation_rows(
                q["answers"], q["kmmlu"], continuations["answers"]
            )
            if name in MODES:
                quant, draft, _ = MODES[name]
                row.update(footprint_data[quant])
                row["draft_file_bytes"] = (
                    ev.read(MANIFEST)[draft]["bytes"] if draft else 0
                )
                ppl = folder / ("q2-ppl.json" if quant == "Q2_K" else "q4-ppl.json")
                if not draft and ppl.exists():
                    teacher = ev.read(ppl)
                    gguf(teacher["provenance"], name, verify=verify)
                    ev.check(
                        teacher["llama_cpp"] == CPP
                        and teacher["dtype"] == "torch.float32",
                        "GGUF scorer",
                    )
                    ev.sha(teacher["library_sha256"])
                    row["wiki"] = ev.distribution(teacher["wiki"], exact=False)
        if not name.startswith("public-") and name not in MODES:
            if workload is None:
                workload = d["workload"]
            ev.check(d["workload"] == workload, "Different prepared engine workload")
            ev.check("public" in d, "Missing public requests")
            row["quick"] = quick(d["quick"], vllm=name in ("vllm-0", "vllm-7"))
        if "public" in d:
            row["public"] = public(d["public"], vllm=name in ("vllm-0", "vllm-7"))
            if name in ("vllm-0", "vllm-7"):
                row["vllm_timing"] = vllm_timing(d)
            prompts[name] = [
                (s["input_sha256"], s["ids_sha256"], s["prompt_tokens"])
                for s in d["public"]["samples"]
            ]
        results[name] = row
    if prompts:
        original = next(iter(prompts.values()))
        for name, inputs in prompts.items():
            ev.check(
                [x[0] for x in inputs] == [x[0] for x in original],
                "Unpaired public inputs",
            )
            results[name]["public"]["same_ids_as_first"] = sum(
                x == y for x, y in zip(original, inputs, strict=True)
            )
    for name, no_spec in (
        ("gguf-mtp", "gguf-q4"),
        ("gguf-dflash", "gguf-q4"),
        ("gguf-head", "gguf-q4"),
        ("vllm-7", "vllm-0"),
        ("hibana-7", "hibana-0"),
    ):
        if name in logs and no_spec in logs:
            results[name]["vs_no_draft"] = draft_effect(logs[no_spec], logs[name])
    if "gguf-q4" in prompts:
        for name in prompts.keys() - {"gguf-q4"}:
            results[name]["public"]["vs_gguf_q4"] = public_pairs(
                logs["gguf-q4"]["public"], logs[name]["public"]
            )
    local_rows(controls, base, results)
    return results


def table(data):
    buf = io.StringIO()
    out = csv.writer(buf, lineterminator="\n")
    out.writerow(
        [
            "profile",
            "prompt",
            "text_bpw",
            "decode_tok_s",
            "total_ms",
            "wall_tok_s",
            "stable",
            "first",
            "natural",
            "json",
            "ppl",
            "public_median",
        ]
    )
    for name, d in sorted(data.items()):
        for label, t in (d.get("cases") or {"public": None}).items():

            def fmt(x):
                return f"{x:.4f}" if x is not None else ""

            out.writerow(
                [
                    name,
                    label,
                    fmt(d.get("text_bpw")),
                    fmt(t["decode_tok_s"]["median"] if t else None),
                    fmt(t["total_ms"]["median"] if t else None),
                    fmt(t["e2e_tok_s"] if t else None),
                    t["stable"] if t else "",
                    *(
                        d.get("quality", {}).get(q, {}).get("correct", "")
                        for q in ("kmmlu", "natural", "json")
                    ),
                    fmt(d.get("wiki", {}).get("ppl")),
                    fmt(
                        d["public"]["decode_tok_s"]["median"] if "public" in d else None
                    ),
                ]
            )
    return buf.getvalue()


def export(path, controls, write=False, verify=False):
    rows = collect(path, controls, verify)
    encoded = json.dumps(rows, sort_keys=True, indent=2, allow_nan=False) + "\n"
    csv_data = table(rows)
    for name, value in [("summary.json", encoded), ("summary.csv", csv_data)]:
        p = path / name
        if write:
            p.write_text(value)
        ev.check(p.read_bytes() == value.encode(), f"Stale {name}")
    files = sorted(p for p in path.iterdir() if p.suffix in (".json", ".csv"))
    ev.check(
        all(re.fullmatch("[a-z0-9.-]+", p.name) for p in files), "Unexpected filename"
    )
    sums = "".join(f"{sha(p)}  {p.name}\n" for p in files)
    checksum = path / "SHA256SUMS"
    if write:
        checksum.write_text(sums)
    ev.check(checksum.read_text() == sums, "Stale checksum")
    print(csv_data, end="")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=OUT)
    parser.add_argument("--controls", type=Path, default=ev.OUT)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--sources", action="store_true")
    args = parser.parse_args()
    export(args.directory, args.controls, args.write, args.sources)
