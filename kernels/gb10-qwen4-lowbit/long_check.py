"""CPU checks for dynamic sparse QSA and long single-request decoding."""

import argparse
import csv
import io
import json
import re
from pathlib import Path

import accelerated_summary as stream
import evidence as ev
import summarize
import trace_check

# (capacity, WikiText-2 token offset, input length, number of generated tokens)
# Every capacity ends on an exact boundary, with an unrelated reset afterwards.
# The last partial group disappears at 2052, the first 513-group selection.
CASES = (
    (4096, 100, 1, 17),
    (4096, 1000, 2044, 21),
    (4096, 4000, 2051, 10),
    (4096, 8000, 3969, 128),
    (4096, 100, 1, 17),
    (8192, 14000, 4091, 13),
    (8192, 22000, 5117, 15),
    (8192, 30000, 8065, 128),
    (8192, 14000, 4091, 13),
    (16384, 49000, 126, 12),
    (16384, 53000, 8187, 18),
    (16384, 70000, 16257, 128),
    (16384, 49000, 126, 12),
    (32768, 113000, 91, 15),
    (32768, 124000, 32641, 128),
    (32768, 113000, 91, 15),
)
LIMITS = (4096, 8192, 16384, 32768)
METHODS = {"reference": 0, "plain": 0, "mtp2": 2, "dfauto": 7, "rust-mtauto": 5}
BINARY = ev.HERE.parent / "gb10-binary-draft"
HERE = ev.HERE
DEST = ev.OUT.parent / "long"
SOURCES = {
    "accuracy.py",
    "benchmark_model.py",
    "record.py",
    "quality.py",
    "long_check.py",
    "long_context.py",
    "boundary.py",
    "study.py",
    "accelerated.py",
    "verify_weights.py",
    "experiment.py",
    "evidence.py",
    "accelerated_summary.py",
    "trace_check.py",
    "summarize.py",
}


CONTROLS = {
    "plain": "ordered",
    "rust-mtauto": "prior_front",
    "mtp2": "cutlass",
    "dfauto": "separate",
}
LABELS = {
    "ordered": "qsa",
    "prior_front": "front",
    "cutlass": "attention",
    "separate": "equations",
}


def control(method):
    return CONTROLS.get(method)


def kernel_counts(counts, method, prompt, prior=False):
    expected = {}
    if method != "reference":
        if prompt >= 256 and not (prior and method == "dfauto"):
            expected["equations"] = 30
            expected["solve"] = 30
        if prompt > 2048 and method != "plain" and not (prior and method == "mtp2"):
            expected["attend"] = 10
    ev.check(counts == expected, "Unexpected Rust prefill calls")


def front_counts(counts, method, prompt, prior=False):
    if prior or method == "reference" or prompt <= 12:
        ev.check(counts == {}, "Unexpected fused prefill")
        return
    ev.check(
        counts.get("routed") == 40 and counts.get("residual") == 80,
        "Incomplete fused prefill",
    )
    allowed = {"routed", "residual"}
    if prompt <= 8192:
        allowed.update(("mid_up", "mid_down", "wide_up"))
    ev.check(
        not (counts.keys() - allowed)
        and all(
            type(v) is int and 1 <= v <= 40
            for k, v in counts.items()
            if k not in ("routed", "residual")
        ),
        "Unexpected expert path",
    )


def order(i, prompt, mode):
    paired = control(mode) is not None
    if not paired:
        return ("main",)
    if mode == "mtp2":
        # One full rotation so each path occurs at each time slot.
        trials = ("main", "prefix", "decode")
        if (prompt + 127).bit_length() % 2:
            trials = trials[::-1]
        return trials[i:] + trials[:i]
    first = (i + (prompt + 127).bit_length()) % 2
    return ("prefix", "main") if first else ("main", "prefix")


def verification_control(row, method, prompt, count):
    paired = method == "mtp2"
    ev.check(
        ("previous_decode" in row) == paired and ("decode_trace" in row) == paired,
        "Wrong decode control",
    )
    if not paired:
        return
    trace = row["trace"]
    ev.check(row["decode_trace"] == ev.fingerprint(trace), "Decode trace")
    prior = row["previous_decode"]
    ev.check(len(prior) == 3 and row["decode_queries"] == 3, "Decode trial count")
    for i, item in enumerate(prior):
        sample(item, count, trace["output_sha256"])
        ev.check(
            item["selectors"] == row["selectors"]
            and item["front"] == row["front"]
            and item["kernels"] == row["kernels"],
            "Changed prompt kernels",
        )
        ev.check(
            item["run"] == i
            and item["order"] == 3 * i + order(i, prompt, method).index("decode"),
            "Wrong decode order",
        )
        ev.check(
            all(
                item[key] == row["timed"][i][key]
                for key in ("matched", "checked", "single_steps")
            ),
            "Different draft or rollback",
        )
    stream.proposals(prior, 2, False)


def calls(method, prompt, ordered=False):
    if method == "reference" or prompt <= 2048:
        return []
    return ["ordered" if ordered else "triangle"] * 10


def sample(shot, n, expected):
    ev.check(
        shot["output_tokens"] == n and shot["output_sha256"] == expected,
        "Wrong timed output",
    )
    first, decode, total = (shot[k] for k in ("ttft_ms", "decode_tok_s", "total_ms"))
    ev.check(
        all(ev.finite(x) and x > 0 for x in (first, decode, total))
        and first + 1000 * (n - 1) / decode <= total + 0.001,
        "Time accounting",
    )


def audit(data, reference, previous, *, git):
    ev.check(
        data["verified"]
        == ev.fingerprint({k: v for k, v in data.items() if k != "verified"}),
        "Edited long-context measurement",
    )
    method = data["mode"]
    trace_check.environment(data, previous)
    ev.check(
        data["profile"] == ("reference" if method == "reference" else "lossless-plus"),
        "Long-context target",
    )
    ev.check(
        data["study_traces"] == ev.fingerprint(previous["traces"]),
        "Different checkpoint output",
    )
    ev.check(
        len(data["rows"]) == len(CASES)
        and list(data["depths"]) == list(map(str, LIMITS)),
        "Coverage",
    )
    ev.check(set(data["sources"]) == SOURCES, "Missing sources")
    origin = data["build"][HERE.name]["kernel"]["commit"]
    ev.check(
        set(data["build"]) == {HERE.name, summarize.ATTN.name, summarize.RMS.name},
        "Missing build",
    )
    for spec in data["build"].values():
        for k in ("kernel", "kernel-builder"):
            ev.check(
                not spec[k]["dirty"]
                and re.fullmatch("[a-f0-9]{40}", spec[k]["commit"]),
                "Uncommitted build",
            )
    for f, digest in data["sources"].items():
        ev.sha(digest)
        if git:
            p = summarize.SOURCES.get(f, HERE) / f
            ev.check(summarize.historical(origin, p) == digest, "Wrong source " + f)
    if method == "rust-mtauto":
        for k in ("kernel", "kernel-builder"):
            spec = data["binary_build"][k]
            ev.check(
                spec["dirty"] is False and re.fullmatch("[0-9a-f]{40}", spec["commit"]),
                "Uncommitted binary search",
            )
        ev.check(
            data["draft_bytes"] == 1717249536 + 71516160
            and data["index_bytes"] == 335728640,
            "Draft or index size",
        )
    if method == "dfauto":
        ev.check(
            data["draft"]
            == "50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d",
            "Draft mismatch",
        )
    if method != "reference":
        ev.check(
            data["matches"] == reference["verified"]
            and data["weights"] == previous["weights"],
            "Reference or weight mismatch",
        )
        ev.check(
            data["sources"] == reference["sources"]
            and data["build"] == reference["build"],
            "Different release",
        )
    stats = {}
    tokens = states = 0
    for cap in LIMITS:
        indices = [i for i, t in enumerate(CASES) if t[0] == cap]
        first, last = (data["rows"][i]["trace"] for i in (indices[0], indices[-1]))
        ev.check(first == last, "Earlier prompts affected a later output")
        info = data["depths"][str(cap)]
        ev.check(
            info["rejected"] == (0 if method == "reference" else 3)
            and info["peak_bytes"] > 0,
            "Invalid guards or memory",
        )
    for case, row, base in zip(CASES, data["rows"], reference["rows"], strict=True):
        cap, offset, prompt, count = case
        n = prompt + count - 1
        ev.check(
            row["capacity"] == cap and row["offset"] == offset and n <= cap,
            "Query bounds",
        )
        ev.check(row["selectors"] == calls(method, prompt), "Unexpected QSA path")
        front_counts(row["front"], method, prompt)
        kernel_counts(row["kernels"], method, prompt)
        trace = row["trace"]
        ev.check(
            trace == base["trace"]
            and (trace["prompt"], trace["output"]) == (prompt, count),
            "Changed reference",
        )
        ev.sha(trace["prompt_sha256"])
        ev.sha(trace["output_sha256"])
        for key in ("raw_sha256", "scores_sha256"):
            ev.check(len(trace[key]) == 1, "Logit count")
            ev.sha(trace[key][0])
        states += ev.cache_size(trace["state"], n)
        tokens += count
        if n != cap:
            ev.check(not row.get("timed"), "Unexpected timing")
            continue
        observations = row["timed"]
        ev.check(
            len(observations) == 3 and [r["run"] for r in observations] == [0, 1, 2],
            "Missing runs",
        )
        key = control(method)
        paired = key is not None
        if paired:
            ev.check(row["control_trace"] == ev.fingerprint(trace), "Control mismatch")
            kernel_counts(row["control_kernels"], method, prompt, True)
        ev.check(
            set(row).intersection(LABELS) == ({key} if paired else set()),
            "Control label",
        )
        comparison = row[key] if paired else []
        ev.check(
            len(comparison) == (3 if paired else 0), "Missing or extra timing control"
        )
        for i, shot in enumerate(observations):
            sequence = order(i, prompt, method)
            for trial in sequence:
                if trial == "decode":
                    continue
                flag = trial == "prefix"
                sample_row = comparison[i] if flag else shot
                front_counts(
                    sample_row["front"], method, prompt, flag and key == "prior_front"
                )
                kernel_counts(sample_row["kernels"], method, prompt, flag)
                if not (flag and key == "prior_front"):
                    ev.check(
                        row["front"] == sample_row["front"], "Changed prefill dispatch"
                    )
                sample(sample_row, count, trace["output_sha256"])
                ev.check(
                    sample_row["selectors"]
                    == calls(method, prompt, flag and key == "ordered")
                    and sample_row["run"] == i
                    and sample_row["order"]
                    == len(sequence) * i + sequence.index(trial),
                    "Selector count or run order",
                )
        verification_control(row, method, prompt, count)
        if paired:
            stream.proposals(
                comparison,
                METHODS[method],
                method == "dfauto",
                mtp_auto=method == "rust-mtauto",
            )
        result = {
            name: ev.describe(observations, name)
            for name in ("ttft_ms", "decode_tok_s", "total_ms")
        }
        result["coverage"] = stream.proposals(
            observations,
            METHODS[method],
            method == "dfauto",
            mtp_auto=method == "rust-mtauto",
        )
        if paired:
            first = ev.describe(comparison, "ttft_ms")
            label = LABELS[key]
            result[key + "_ttft_ms"] = first
            result[label + "_speedup"] = first["median"] / result["ttft_ms"]["median"]
            result[label + "_wins"] = sum(
                a["ttft_ms"] < b["ttft_ms"]
                for a, b in zip(observations, comparison, strict=True)
            )
        if method == "mtp2":
            old = row["previous_decode"]
            result["prior_decode_tok_s"] = ev.describe(old, "decode_tok_s")
            result["verification_ratio"] = (
                result["decode_tok_s"]["median"]
                / result["prior_decode_tok_s"]["median"]
            )
            result["verification_wins"] = sum(
                a["decode_tok_s"] > b["decode_tok_s"]
                for a, b in zip(observations, old, strict=True)
            )
        result["speedup"] = (
            result["decode_tok_s"]["median"]
            / ev.describe(base["timed"], "decode_tok_s")["median"]
        )
        result["end_to_end_ratio"] = (
            ev.describe(base["timed"], "total_ms")["median"]
            / result["total_ms"]["median"]
        )
        result["peak_gib"] = data["depths"][str(cap)]["peak_bytes"] / (2**30)
        stats[str(cap)] = result
    return {
        "cases": len(CASES),
        "logits": tokens * ev.V,
        "tokens": tokens,
        "cache_elements": states,
        "timing": stats,
    }


def export(folder, records, *, git, write, complete):
    base = ev.read(folder / "reference.json")
    profiles = {p.stem for p in folder.glob("*.json") if p.stem != "summary"}
    ev.check(
        profiles <= METHODS.keys() and (not complete or profiles == METHODS.keys()),
        "Modes missing or unknown",
    )
    result = {}
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(
        [
            "mode",
            "capacity",
            "prompt",
            "output",
            "ttft_ms",
            "decode_tok_s",
            "total_ms",
            "decode_speedup",
            "request_speedup",
            "peak_gib",
            "ordered_ttft_ms",
            "qsa_ratio",
            "qsa_wins",
            "prior_front_ttft_ms",
            "front_ratio",
            "front_wins",
            "cutlass_ttft_ms",
            "attention_ratio",
            "attention_wins",
            "separate_ttft_ms",
            "equations_ratio",
            "equations_wins",
            "prior_decode_tok_s",
            "verification_ratio",
            "verification_wins",
        ]
    )
    for method in METHODS:
        if method not in profiles:
            continue
        data = ev.read(folder / (method + ".json"))
        ev.check(data["mode"] == method, "Wrong mode")
        old = ev.read(records / (data["profile"] + ".json"))
        result[method] = audit(data, base, old, git=git)
        for cap, s in result[method]["timing"].items():
            rates = [
                s[key]["median"] for key in ("ttft_ms", "decode_tok_s", "total_ms")
            ]
            w.writerow(
                [
                    method,
                    cap,
                    int(cap) - 127,
                    128,
                    *[
                        round(v, 4)
                        for v in (
                            *rates,
                            s["speedup"],
                            s["end_to_end_ratio"],
                            s["peak_gib"],
                        )
                    ],
                    s.get("ordered_ttft_ms", {}).get("median"),
                    s.get("qsa_speedup"),
                    s.get("qsa_wins"),
                    s.get("prior_front_ttft_ms", {}).get("median"),
                    s.get("front_speedup"),
                    s.get("front_wins"),
                    s.get("cutlass_ttft_ms", {}).get("median"),
                    s.get("attention_speedup"),
                    s.get("attention_wins"),
                    s.get("separate_ttft_ms", {}).get("median"),
                    s.get("equations_speedup"),
                    s.get("equations_wins"),
                    s.get("prior_decode_tok_s", {}).get("median"),
                    s.get("verification_ratio"),
                    s.get("verification_wins"),
                ]
            )
    for name, encoded in [
        ("summary.json", json.dumps(result, indent=2, allow_nan=False) + "\n"),
        ("summary.csv", buf.getvalue()),
    ]:
        p = folder / name
        if write:
            p.write_text(encoded)
        ev.check(p.read_text() == encoded, "Stale long-context table")
    print("Checked", len(result), "modes with", len(CASES), "requests each")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path, nargs="?", default=DEST)
    cli.add_argument("--records", type=Path, default=ev.OUT)
    for flag in ("write", "complete", "git"):
        cli.add_argument("--" + flag, action="store_true")
    export(**vars(cli.parse_args()))
