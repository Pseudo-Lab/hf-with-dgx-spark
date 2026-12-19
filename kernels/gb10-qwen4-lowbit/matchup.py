"""Compare single-request GB10 runs with identical input IDs. CPU only.

All performance pairs are grouped by question. A driver exposing text alone
cannot support a token ID claim, even if two strings happen to be identical.
"""

import argparse
import csv
import io
import json
from statistics import median

import accelerated_summary as accelerated
import community_summary as community
import evidence as ev
import footprint
import matchup_chart
import nv_payload
import velo_payload
import velo_score

ROOT = ev.OUT.parent
IDS = ("input_sha256", "ids_sha256", "prompt_tokens", "tag", "kind")
KREW = "KREW/"
STOCK = "Transformers"
LABELS = {
    "gguf-q4": "llama.cpp Q4",
    "gguf-q2": "llama.cpp Q2",
    "gguf-head": "llama.cpp Q4 · MTP Q2",
    "gguf-mtp": "llama.cpp Q4 · MTP",
    "gguf-dflash": "llama.cpp Q4 · DFlash2",
    "hibana-0": "Hibana NVFP4",
    "hibana-7": "Hibana NVFP4 · DFlash2",
    "hibana-fast-12": "Hibana fast W3",
    "vllm-0": "vLLM NVFP4",
    "vllm-7": "vLLM NVFP4 · DFlash2",
    "bf16": "veloGB10 BF16",
    "bf16-mtp": "veloGB10 BF16 · MTP",
    "bf16-warp": "veloGB10 BF16 · DWarp",
    "v335-warp": "veloGB10 VeloQ1 3.35",
    "v226-warp": "veloGB10 VeloQ1 2.26",
}


def compare_rows(stock, sample, *, vllm=False):
    """Check the unit of every public measurement against the original."""
    pairs = list(zip(stock["samples"], sample["samples"], strict=True))
    ev.check(
        len(pairs) == 24 and all(all(a[k] == b[k] for k in IDS) for a, b in pairs),
        "Public inputs changed",
    )
    ev.check(
        all(
            a["kind"] == b["kind"]
            for (a, _), (b, _) in zip(pairs[:12], pairs[12:], strict=True)
        ),
        "Question categories changed",
    )
    flags = ["output_sha256" in b for _, b in pairs]
    ev.check(all(flags) or not any(flags), "Partial ID evidence")
    exact = None
    if all(flags):
        exact = sum(
            all(a[k] == b[k] for k in ("output_tokens", "output_sha256", "stop"))
            for a, b in pairs
        )
    summary = community.public(sample, vllm=vllm)
    kinds = {row["kind"] for _, row in pairs}
    tasks = {}
    for category in sorted(kinds):
        rows = [b for _, b in pairs if b["kind"] == category]
        tasks[category] = {
            "samples": len(rows),
            "decode": median(r["decode_tok_s"] for r in rows),
            "wall": 1000
            * sum(r["output_tokens"] for r in rows)
            / sum(r["total_ms"] for r in rows),
        }
    return {
        "decode": summary["decode_tok_s"]["median"],
        "wall": summary["e2e_tok_s"],
        "ttft_ms": summary["ttft_ms"]["median"],
        "tokens": summary["outputs"],
        "at_limit": summary["at_limit"],
        "same_ids": exact,
        "tasks": tasks,
    }


def paired(fast, reference):
    """Cluster the two tagged repetitions, and retain the full vector."""
    out = community.public_pairs(reference, fast)
    ev.check(out.pop("matched"), "Unmatched prompts")
    for metric in ("decode_tok_s", "e2e_tok_s"):
        x = out[metric]
        v = x["by_prompt"]
        # Sensitivity to any one question in this small, fixed collection.
        changes = [median(v[:i] + v[i + 1 :]) for i in range(12)]
        x["omit_one"] = [min(changes), max(changes)]
        x["ties"] = sum(y == 1 for y in v)
    return out


def envelope(rows):
    """Observed non-dominated set. No pooling or significance inference."""
    axes = ("wall", "kmmlu", "json")

    def better(a, b):
        return all(a[k] >= b[k] for k in axes) and any(a[k] > b[k] for k in axes)

    for entry in rows.values():
        entry["dominated_by"] = sorted(k for k, r in rows.items() if better(r, entry))


def collect(*, git=False):
    root = ROOT
    fixed = community.collect(root / "community", ev.OUT, True)
    active = accelerated.collect(
        root / "accelerated", ev.OUT, root, root / "community", git
    )
    nv = nv_payload.check(ev.read(root / "nv-sizes.json"))
    samples = {}
    rows = {}
    stock = ev.read(root / "public-reference.json")["public"]
    control = ev.read(ev.OUT / "lossless-plus-answers.json")["answers"]
    original = ev.read(ev.OUT / "reference.json")["quality"]["checks"]

    def put(name, file, cases, answers, checks, bits, kind, pieces=False):
        ev.check(
            name not in rows
            and (
                bits is None
                if name == LABELS["hibana-fast-12"]
                else (bits is not None and 0 < bits <= 16)
            ),
            "Invalid name or payload",
        )
        doc = ev.read(root / file)["public"]
        if pieces:
            doc = dict(
                doc,
                samples=[
                    dict(x, text_sha256=x["pieces_sha256"]) for x in doc["samples"]
                ],
            )
        samples[name] = doc
        item = compare_rows(
            stock, doc, vllm=file in ("community/vllm-0.json", "community/vllm-7.json")
        )
        ev.check(len(answers) == 250 and len(checks) == 32, "Missing answers")
        ev.check(
            all(
                (x["subject"], x["row"]) == (y["subject"], y["row"])
                for x, y in zip(answers, control, strict=True)
            ),
            "Different subjects",
        )
        q = ev.transitions(control, answers)
        structured = ev.transitions(original, checks)
        if kind == "original":
            ev.check(
                item["same_ids"] == 24 and answers == control and checks == original,
                "Lossless answer mismatch",
            )
        item.update(
            file=file,
            kind=kind,
            text_bpw=bits,
            kmmlu=q["correct"],
            json=structured["correct"],
            transitions={"kmmlu": q, "json": structured},
        )
        for prompt in ("short", "code"):
            timed = cases[prompt]
            item[prompt] = {k: timed[k]["median"] for k in ("total_ms", "decode_tok_s")}
            item[prompt]["stable"] = timed.get(
                "stable", timed.get("stable_pieces", True)
            )
        rows[name] = item

    put(
        STOCK,
        "public-reference.json",
        fixed["krew-reference"]["cases"],
        control,
        original,
        16.0,
        "original",
    )
    for alias, stat in sorted(active.items()):
        model = stat["target"]
        answers = ev.read(ev.OUT / (model + "-answers.json"))["answers"]
        checks = ev.read(ev.OUT / (model + ".json"))["quality"]["checks"]
        timed = {k: r["128"] for k, r in stat["timing"].items()}
        kind = "original" if model == "lossless-plus" else "weight-only"
        put(
            KREW + alias,
            "accelerated/" + alias + ".json",
            timed,
            answers,
            checks,
            stat["text_bpw"],
            kind,
        )
    for mode, s in sorted(fixed.items()):
        if mode.startswith("krew-"):
            if "public" in s:
                model = mode.removeprefix("krew-")
                put(
                    KREW + model + "/classic",
                    "community/public-" + model + ".json",
                    s["cases"],
                    ev.read(ev.OUT / (model + "-answers.json"))["answers"],
                    ev.read(ev.OUT / (model + ".json"))["quality"]["checks"],
                    s["text_bpw"],
                    "original" if model == "lossless-plus" else "weight-only",
                )
            continue
        file = "community/" + mode + ".json"
        assessment = ev.read(root / file)["quality"]
        bits = s.get("text_bpw", nv["source_text_bpw"])
        if mode == "hibana-fast-12":
            # Two overlapping checkpoints, plus runtime packing. A single
            # on-disk bit count would depend on which tensors were replaced.
            bits = None
        put(
            LABELS[mode],
            file,
            s["cases"],
            assessment["answers"],
            assessment["checks"],
            bits,
            "external",
        )
    velo = root / "velo"
    if velo.exists():
        report = ev.read(root / "velo-sizes.json")
        sizes = velo_payload.aggregate(
            report["layouts"], ev.read(velo_payload.MANIFEST)
        )
        ev.check(
            report["manifest_sha256"] == velo_score.probe.sha(velo_payload.MANIFEST)
            and report["sizes"] == sizes,
            "Inconsistent veloGB10 payload",
        )
        for mode, s in velo_score.collect(velo).items():
            file = "velo/" + mode + ".json"
            raw = ev.read(root / file)
            assessment = raw["quality"]
            target = velo_score.probe.VARIANTS[mode][0]
            put(
                LABELS[mode],
                file,
                s["cases"],
                assessment["kmmlu"],
                assessment["checks"],
                sizes[target]["text_bpw"],
                "external",
                True,
            )
    envelope(rows)
    compares = {}
    for local, x in samples.items():
        if local.startswith(KREW):
            compares[local] = {
                name: paired(x, y) for name, y in samples.items() if name != local
            }
    return {"text_parameters": footprint.TEXT, "modes": rows, "comparisons": compares}


def table(rows):
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    columns = (
        "kind",
        "text_bpw",
        "decode",
        "wall",
        "ttft_ms",
        "at_limit",
        "tokens",
        "same_ids",
        "kmmlu",
        "json",
    )
    names = ("short", "code")
    fields = ("decode_tok_s", "total_ms", "stable")
    writer.writerow(
        [
            "mode",
            *columns,
            *[p + "_" + k for p in names for k in fields],
            "frontier",
            "record",
        ]
    )

    def clean(value):
        return round(value, 6) if type(value) is float else value

    for name, stats in sorted(rows.items(), key=lambda item: -item[1]["wall"]):
        writer.writerow(
            [
                name,
                *[clean(stats[k]) for k in columns],
                *[clean(stats[p][k]) for p in names for k in fields],
                not stats["dominated_by"],
                stats["file"],
            ]
        )
    return buf.getvalue()


def encoded(data):
    """One record per line for the comparisons that grow quadratically."""

    def compact(x):
        return json.dumps(x, ensure_ascii=False, allow_nan=False, sort_keys=True)

    def rows(items, offset):
        return ",\n".join(
            " " * offset + compact(k) + ": " + compact(v)
            for k, v in sorted(items.items())
        )

    pairs = ",\n".join(
        "    " + compact(key) + ": {\n" + rows(items, 6) + "\n    }"
        for key, items in sorted(data["comparisons"].items())
    )
    return (
        '{\n  "text_parameters": ' + compact(data["text_parameters"]) + ",\n"
        '  "modes": {\n' + rows(data["modes"], 4) + "\n  },\n"
        '  "comparisons": {\n' + pairs + "\n  }\n}\n"
    )


def check(data, write):
    for ext, body in [
        ("json", encoded(data)),
        ("csv", table(data["modes"])),
        ("svg", matchup_chart.render(data["modes"])),
    ]:
        name = ROOT / ("matchup." + ext)
        if write:
            name.write_text(body)
        ev.check(name.read_text() == body, "Stale comparison file " + str(name))
    print(table(data["modes"]), end="")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--git", action="store_true")
    args = parser.parse_args()
    check(collect(git=args.git), args.write)
