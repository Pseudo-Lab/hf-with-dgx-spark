"""Score veloGB10 HTTP responses locally and release only derived observations.

The completion endpoint emits UTF-8 strings with special tokens removed.
Even matching every decoded piece is insufficient to claim token equality.
No detokenization/re-tokenization of the *inputs* is allowed.
"""

import argparse
import csv
import io
import json
from pathlib import Path
from statistics import median

import community_summary as community
import evidence as ev
import grading
import quick_suite
import velo_probe as probe

OUT = ev.OUT.parent / "velo"
INPUT = "0fc0f8c513beff5fb9badda24546eb9648508699dfdc6e4bda75342c5aedac19"
META = ("variant", "config", "workload", "smoke", "runner_sha256")
IDENTITY = ("input_sha256", "tag", "kind", "ids_sha256", "prompt_tokens")
TIMING = ("total_ms", "output_tokens", "stop")
STREAM = ("ttft_ms", "decode_tok_s", "pieces_sha256")


def checked_meta(raw):
    name = raw["variant"]
    ev.check(raw["smoke"] is False, "Smoke data is ineligible")
    ev.check(raw["config"] == probe.config(name), "Different server settings")
    ev.check(raw["runner_sha256"] == probe.sha(Path(probe.__file__)), "Changed client")
    ev.check(raw["workload"] == INPUT, "Unexpected input IDs or limits")
    return {k: raw[k] for k in META}


def extract(case, row, fixed=False, stream=False):
    # Construct an allowlist instead of removing the expected private fields.
    item = {k: row[k] for k in IDENTITY if k in case}
    item["prompt_tokens"] = row["prompt_tokens"]
    ev.check(
        all(item[k] == v for k, v in case.items() if k not in ("ids", "n"))
        and case["ids_sha256"] == ev.fingerprint(case["ids"])
        and row["prompt_tokens"] == len(case["ids"]),
        "Wrong prompt or execution order",
    )
    item.update({k: row[k] for k in TIMING})
    if not stream:
        value = row["text"]
        ev.check(
            isinstance(value, str) and ev.fingerprint(value) == row["text_sha256"],
            "Text digest",
        )
        item["text_sha256"] = row["text_sha256"]
        item["characters"] = len(value)
        item["replacements"] = value.count("\ufffd")
    else:
        pieces = row["pieces"]
        ev.check(
            len(pieces) == row["output_tokens"]
            and all(isinstance(p, str) for p in pieces)
            and ev.fingerprint(pieces) == row["pieces_sha256"],
            "Invalid decoded pieces",
        )
        item.update({k: row[k] for k in STREAM})
        item["replacements"] = sum(p.count("\ufffd") for p in pieces)
    check_lengths(item, case["n"], fixed, stream)
    return item


def check_lengths(row, limit, fixed=False, stream=False):
    n, reason, ms = (row[k] for k in ("output_tokens", "stop", "total_ms"))
    ev.check(
        type(n) is int
        and 0 <= n <= limit
        and reason in ("length", "stop")
        and (n == limit or reason == "stop")
        and (not fixed or n == limit)
        and ev.finite(ms)
        and ms > 0,
        "Invalid completion",
    )
    ev.sha(row["ids_sha256"])
    ev.check(
        type(row.get("replacements")) is int and row["replacements"] >= 0,
        "Invalid replacement character count",
    )
    if not stream:
        ev.check(
            type(row["characters"]) is int and row["characters"] >= row["replacements"],
            "Invalid text length",
        )
    if stream:
        ev.sha(row["pieces_sha256"])
        ev.check(
            n >= 2 and all(ev.finite(row[k]) and row[k] > 0 for k in STREAM[:2]),
            "Invalid SSE timing",
        )
        ev.check(
            row["ttft_ms"] + (n - 1) * 1000 / row["decode_tok_s"] <= ms + 1e-3,
            "Elapsed time",
        )
    else:
        ev.sha(row["text_sha256"])


def agree(pieces, expected):
    n = next(
        (i for i, (a, b) in enumerate(zip(pieces, expected)) if a != b),
        min(len(pieces), len(expected)),
    )
    return {
        "reference_pieces_sha256": ev.fingerprint(expected),
        "common_prefix_pieces": n,
    }


def complete(case, received, expected):
    item = extract(case, received, fixed=True)
    item.update(
        reference_text_sha256=ev.fingerprint(expected),
        reference_characters=len(expected),
        common_prefix_characters=agree(received["text"], expected)[
            "common_prefix_pieces"
        ],
    )
    return item


def validate_complete(item):
    check_lengths(item, 128, fixed=True)
    ev.sha(item["reference_text_sha256"])
    n = item["common_prefix_characters"]
    a, b = item["characters"], item["reference_characters"]
    same = item["reference_text_sha256"] == item["text_sha256"]
    ev.check(
        type(n) is int
        and type(b) is int
        and 0 <= n <= min(a, b)
        and (n == a == b) == same,
        "Inconsistent whole-text comparison",
    )
    return same


def score(raw, args):
    import engines
    from community import AutoTokenizer, q

    result = checked_meta(raw)
    spec = engines.workload(args.root, args.public, args.quick)
    ev.check(ev.fingerprint(spec) == INPUT, "Reference prompt suite has changed")
    stock = ev.read(ev.OUT / "reference.json")
    tok = AutoTokenizer.from_pretrained(
        args.root / "tokenizer-compat", local_files_only=True
    )
    result.update(
        scorer_sha256=probe.sha(Path(grading.__file__)),
        cases={},
        complete_text={},
        quality={},
    )
    for name, question in spec["cases"].items():
        expected = [
            tok.backend_tokenizer.decode([i], skip_special_tokens=True)
            for i in stock["traces"][name]["output"]
        ]
        series = []
        for obs in raw["cases"][name]:
            row = extract(question, obs, True, True)
            row.update(agree(obs["pieces"], expected))
            series.append(row)
        result["cases"][name] = series
        full = tok.backend_tokenizer.decode(
            stock["traces"][name]["output"], skip_special_tokens=True
        )
        result["complete_text"][name] = complete(
            question, raw["complete_text"][name], full
        )
    for key, suite in (("kmmlu", q.questions()), ("checks", q.exercises())):
        rows = []
        for task, question, obs in zip(
            suite, spec[key], raw["quality"][key], strict=True
        ):
            row = extract(question, obs)
            if key == "kmmlu":
                subject, index, _, label = task
                letter = grading.leading(obs["text"])
                row.update(
                    subject=subject, row=index, letter=letter, correct=letter == label
                )
            else:
                row.update(
                    task=task[0],
                    correct=obs["stop"] == "stop"
                    and q.exact_array(obs["text"], task[-1]),
                )
            rows.append(row)
        result["quality"][key] = rows
    for key in ("public", "quick"):
        header = {k: spec[key][k] for k in ("source", "sha256")}
        ev.check(all(raw[key][k] == v for k, v in header.items()), "Source mismatch")
        result[key] = header
    result["public"]["samples"] = [
        extract(question, obs, stream=True)
        for question, obs in zip(
            spec["public"]["samples"], raw["public"]["samples"], strict=True
        )
    ]
    result["quick"]["cases"] = {
        name: [
            extract(question, obs, stream=True) for obs in raw["quick"]["cases"][name]
        ]
        for name, question in spec["quick"]["cases"].items()
    }
    result["verified"] = ev.fingerprint(result)
    return result


def timing(rows, *, fixed=False):
    ev.check(len(rows) == 3, "Requires three measurements")
    for r in rows:
        check_lengths(r, 128 if fixed else 512, fixed, True)
    return {
        "stable_pieces": len({(r["pieces_sha256"], r["stop"]) for r in rows}) == 1,
        "decode_tok_s": ev.describe(rows, "decode_tok_s"),
        "ttft_ms": ev.describe(rows, "ttft_ms"),
        "total_ms": ev.describe(rows, "total_ms"),
        "e2e_tok_s": median(1000 * r["output_tokens"] / r["total_ms"] for r in rows),
        "output_tokens": [r["output_tokens"] for r in rows],
    }


def summary(raw, stock, answers, public, name):
    ev.check(
        raw["variant"] == name
        and raw["verified"]
        == ev.fingerprint({k: v for k, v in raw.items() if k != "verified"}),
        "Unexpected result or digest",
    )
    checked_meta(raw)
    ev.check(
        raw["scorer_sha256"] == probe.sha(Path(grading.__file__)), "Grader changed"
    )
    ev.check(
        raw["cases"].keys() == raw["complete_text"].keys() == ev.CASES.keys(),
        "Fixed cases",
    )
    out = {"cases": {}, "quality": {}, "quick": {}}
    for k, rows in raw["cases"].items():
        rec = timing(rows, fixed=True)
        ev.check(
            len({r["reference_pieces_sha256"] for r in rows}) == 1, "Baseline changed"
        )
        for r in rows:
            ev.check(
                (r["prompt_tokens"], r["ids_sha256"]) == ev.CASES[k], "Fixed input"
            )
            ev.sha(r["reference_pieces_sha256"])
            common = r["common_prefix_pieces"]
            ev.check(
                type(common) is int
                and 0 <= common <= 128
                and (common == 128)
                == (r["reference_pieces_sha256"] == r["pieces_sha256"]),
                "Wrong prefix",
            )
        full = raw["complete_text"][k]
        ev.check(
            (full["prompt_tokens"], full["ids_sha256"]) == ev.CASES[k],
            "Whole-text input",
        )
        out["cases"][k] = dict(
            rec,
            reference_prefixes=[r["common_prefix_pieces"] for r in rows],
            whole_text_equal=validate_complete(full),
            common_prefix_characters=full["common_prefix_characters"],
            replacements=full["replacements"],
            stream_replacements=[r["replacements"] for r in rows],
        )
    for key in ("kmmlu", "checks"):
        quiz = key == "kmmlu"
        base = stock["quality"][key]
        control = answers["answers"] if quiz else base
        rows = raw["quality"][key]
        ev.check(len(rows) == len(base) == (250 if quiz else 32), "Number of questions")
        for r, b, a in zip(rows, base, control, strict=True):
            check_lengths(r, 32 if quiz else 48)
            ev.check(
                r["ids_sha256"] == b["ids_sha256"] and type(r["correct"]) is bool,
                "Quality input or label",
            )
            if quiz:
                ev.check(
                    r["letter"] in ("A", "B", "C", "D", "other")
                    and (not r["correct"] or r["letter"] != "other")
                    and (r["subject"], r["row"])
                    == (b["subject"], b["row"])
                    == (a["subject"], a["row"])
                    and (r["letter"] != a["letter"] or r["correct"] == a["correct"]),
                    "Multiple choice grading",
                )
            else:
                ev.check(
                    r["task"] == b["task"]
                    and (not r["correct"] or r["stop"] == "stop"),
                    "JSON grading",
                )
        out["quality"][key] = dict(
            ev.transitions(control, rows),
            stopped=sum(r["stop"] == "stop" for r in rows),
            control_correct=sum(a["correct"] for a in control),
            with_replacements=sum(r["replacements"] > 0 for r in rows),
        )
    out["quality"]["kmmlu"]["unparsed"] = sum(
        r["letter"] == "other" for r in raw["quality"]["kmmlu"]
    )
    samples = raw["public"]["samples"]
    for x, y in zip(samples, public["samples"], strict=True):
        ev.check(all(x[k] == y[k] for k in IDENTITY), "Public input")
        check_lengths(x, 512, stream=True)
    # Use the shared timing checks. The stream digest covers decoded strings.
    data = dict(
        raw["public"],
        samples=[dict(x, text_sha256=x["pieces_sha256"]) for x in samples],
    )
    out["public"] = community.public(data)
    quick = raw["quick"]
    ev.check(
        quick["source"] == quick_suite.SOURCE
        and quick["sha256"] == quick_suite.DIGEST
        and quick["cases"].keys() == quick_suite.INPUTS.keys(),
        "Quick input",
    )
    for k, rows in quick["cases"].items():
        ev.check(
            all(
                (r["prompt_tokens"], r["ids_sha256"], r["input_sha256"])
                == quick_suite.INPUTS[k]
                and r["kind"] == k
                for r in rows
            ),
            "Quick input hash",
        )
        out["quick"][k] = timing(rows)
    return out


def paired_strings(control, selected, key):
    """Compare visible responses under the same engine. Neither digest covers IDs."""
    matched = same_stop_length = 0
    for a, b in zip(control, selected, strict=True):
        ev.check(a["ids_sha256"] == b["ids_sha256"], "Unpaired input")
        if key == "pieces_sha256":
            ev.check(all(a[k] == b[k] for k in IDENTITY), "Unpaired stream")
        if a[key] == b[key]:
            matched += 1
            same_stop_length += (a["stop"], a["output_tokens"]) == (
                b["stop"],
                b["output_tokens"],
            )
    return {"n": len(control), "same": matched, "same_stop_length": same_stop_length}


def compare_base(control, selected):
    result = {
        "public_pieces": paired_strings(
            control["public"]["samples"],
            selected["public"]["samples"],
            "pieces_sha256",
        )
    }
    for k in ("kmmlu", "checks"):
        result[k + "_text"] = paired_strings(
            control["quality"][k], selected["quality"][k], "text_sha256"
        )
    return result


def collect(folder):
    stock = ev.read(ev.OUT / "reference.json")
    answers = ev.read(ev.OUT / "lossless-plus-answers.json")
    public = ev.read(ev.OUT.parent / "public-reference.json")["public"]
    data = {}
    records = {}
    for name in probe.VARIANTS:
        path = folder / (name + ".json")
        if path.is_file():
            records[name] = ev.read(path)
            data[name] = summary(records[name], stock, answers, public, name)
    if folder.resolve() == OUT.resolve():
        ev.check(data.keys() == probe.VARIANTS.keys(), "Missing published variant")
    if "bf16" in records:
        for name, row in data.items():
            row["vs_velo_bf16"] = compare_base(records["bf16"], records[name])
    ev.check(data, "Missing records")
    return data


def table(rows):
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(
        [
            "variant",
            "short_tps",
            "code_tps",
            "short_ms",
            "code_ms",
            "public_tps",
            "public_tokens",
            "prose_tps",
            "quick_code_tps",
            "kmmlu_correct",
            "kmmlu_unparsed",
            "json_correct",
        ]
    )
    for name, rec in rows.items():
        w.writerow(
            [
                name,
                *[
                    round(rec["cases"][k][metric]["median"], 4)
                    for metric in ("decode_tok_s", "total_ms")
                    for k in ev.CASES
                ],
                round(rec["public"]["decode_tok_s"]["median"], 4),
                rec["public"]["outputs"],
                *[
                    round(rec["quick"][k]["decode_tok_s"]["median"], 4)
                    for k in ("prose", "code")
                ],
                rec["quality"]["kmmlu"]["correct"],
                rec["quality"]["kmmlu"]["unparsed"],
                rec["quality"]["checks"]["correct"],
            ]
        )
    return buf.getvalue()


def save(path, data, write):
    if write:
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(data)
    ev.check(path.read_text() == data, f"Stale output {path.name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=OUT)
    parser.add_argument("--write", action="store_true")
    parser.add_argument(
        "--regrade",
        type=Path,
        nargs=4,
        metavar=("CHECKPOINT", "PUBLIC", "QUICK", "RESPONSES"),
    )
    args = parser.parse_args()
    if args.regrade:
        args.root, args.public, args.quick, work = args.regrade
        paths = [
            work / (v + ".json")
            for v in probe.VARIANTS
            if (work / (v + ".json")).exists()
        ]
        ev.check(paths, "No private responses")
        for path in paths:
            result = score(ev.read(path), args)
            ev.check(result["variant"] == path.stem, "Misnamed record")
            save(
                args.folder / path.name,
                json.dumps(result, indent=2, allow_nan=False) + "\n",
                args.write,
            )
    rows = collect(args.folder)
    save(
        args.folder / "summary.json",
        json.dumps(rows, indent=2, allow_nan=False) + "\n",
        args.write,
    )
    save(args.folder / "summary.csv", table(rows), args.write)
    print(table(rows), end="")
