"""Update the self-contained review page from the audited task and split tables."""

import argparse
import csv
import json
import math
from itertools import combinations

import answer_time
import blend_paired
import compare_intervals
import evidence as ev
import qwengine_paths

ROOT = ev.OUT.parent
TASKS = {"all": 450, "kmmlu": 250, "ko": 100, "en": 100}
COLUMNS = (
    "correct",
    "matching_sequences",
    "tokens",
    "wall_seconds",
    "correct_per_minute",
    "wall_tok_s",
    "ms_p50",
    "ms_p95",
    "wrong_seconds",
)
LAYOUTS = {
    "spread4": "KREW Spread4",
    "blend4": "KREW Blend4",
    "channel4": "KREW Channel4",
}
BINS = ("same", "first", "2-64", "65+", "all")
START = '<script type="application/json" id="measured">'
END = "</script>"
MODES = ("qwengine-base", "qwengine-mtp", "qwengine-df", "bloomery-base", "bloomery-df")


def read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def records(rows, names):
    by_task = {k: {} for k in TASKS}
    for v in rows:
        path, task = v["path"], v["task"]
        data = by_task[task]
        ev.check(
            int(v["questions"]) == TASKS[task] and path not in data,
            "Unexpected questions",
        )
        data[path] = r = {
            k: (int(v[k]) if i < 3 else float(v[k])) for i, k in enumerate(COLUMNS)
        }
        seconds = r["wall_seconds"]
        ev.check(
            0 < seconds
            and math.isfinite(seconds)
            and 0 < r["ms_p50"] <= r["ms_p95"] <= seconds * 1000
            and 0 <= r["wrong_seconds"] <= seconds
            and all(0 <= r[k] <= TASKS[task] for k in COLUMNS[:2])
            and r["tokens"] >= TASKS[task]
            and math.isclose(r["wall_tok_s"], r["tokens"] / seconds)
            and math.isclose(r["correct_per_minute"], r["correct"] * 60 / seconds),
            "Incorrect rate",
        )
    ev.check(
        all(set(data) == set(names) for data in by_task.values()), "Missing execution"
    )
    for path in names:
        for key in COLUMNS[:4]:
            ev.check(
                math.isclose(
                    by_task["all"][path][key],
                    sum(by_task[t][path][key] for t in ("kmmlu", "ko", "en")),
                ),
                "Totals disagree",
            )
    return by_task


def differences(rows, modes, totals):
    result = []
    for a, b in combinations(modes, 2):
        counts = {}
        for r in rows:
            if (r["left"], r["right"]) != (a, b):
                continue
            ev.check(r["split"] not in counts, "Duplicate change bucket")
            counts[r["split"]] = [
                int(r[k]) for k in ("questions", "wrong_to_correct", "correct_to_wrong")
            ]
        ev.check(
            set(counts) == set(BINS)
            and all(
                0 <= gain + loss <= n and min(gain, loss) >= 0
                for n, gain, loss in counts.values()
            ),
            "Missing or invalid decisions",
        )
        values = [counts[k] for k in BINS[:-1]]
        n, gain, loss = counts["all"]
        ev.check(
            [sum(v) for v in zip(*values, strict=True)] == [n, gain, loss]
            and n == 450
            and values[0][1:] == [0, 0]
            and totals[b]["correct"] - totals[a]["correct"] == gain - loss,
            "Unpaired grades",
        )
        result.append({"a": a, "b": b, "counts": values})
    ev.check(len(rows) == len(result) * len(BINS), "Unexpected comparisons")
    return result


def matched(series, data):
    """Count paired outcomes once, in the same direction as each pair of path keys."""
    result = {}
    for task, n in TASKS.items():
        rows = result[task] = {}
        for a, b in combinations(data[task], 2):
            ref, alt = series[a][0], series[b][0]
            same = new = lost = both = both_wrong = 0
            for x, y in zip(ref, alt, strict=True):
                ev.check(
                    x["task"] == y["task"] and x["ids_sha256"] == y["ids_sha256"],
                    "Mismatched panels",
                )
                if task != "all" and task != x["task"]:
                    continue
                equal = x["output_sha256"] == y["output_sha256"]
                left, right = x["correct"], y["correct"]
                ev.check(
                    not equal or left == right, "Identical tokens graded differently"
                )
                same += equal
                new += right and not left
                lost += left and not right
                both += left and right
                both_wrong += not (left or right)
            ev.check(
                both + both_wrong + new + lost == n
                and both + lost == data[task][a]["correct"]
                and both + new == data[task][b]["correct"]
                and (a != "reference" or same == data[task][b]["matching_sequences"])
                and (b != "reference" or same == data[task][a]["matching_sequences"]),
                "Invalid paired table",
            )
            rows[a + "/" + b] = [same, lost, new]
    return result


def update(path, names, modes, data, changes, series, *, write):
    ev.check(set(modes) <= names.keys(), "Unknown NVFP4 path")
    payload = {
        "names": names,
        "modes": modes,
        "tasks": TASKS,
        "results": data,
        "pairs": differences(changes, modes, data["all"]),
        "matched": matched(series, data),
        "bands": compare_intervals.compare({k: series[k] for k in names}, TASKS),
    }
    for pair in payload["pairs"]:
        a, b = pair["a"], pair["b"]
        same, loss, gain = payload["matched"]["all"][a + "/" + b]
        ev.check(
            pair["counts"][0][0] == same
            and sum(r[1] for r in pair["counts"]) == gain
            and sum(r[2] for r in pair["counts"]) == loss,
            "Token and grade tables disagree",
        )
    encoded = json.dumps(
        payload, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).replace("<", "\\u003c")
    original = path.read_text(encoding="utf-8")
    ev.check(original.count(START) == 1, "Missing data container")
    head, remaining = original.split(START)
    _, tail = remaining.split(END, 1)
    body = head + START + "\n" + encoded + "\n" + END + tail
    if write:
        path.write_text(body, encoding="utf-8")
    ev.check(path.read_text(encoding="utf-8") == body, "Stale reviewer page")


MTP = {
    "c4-base": "KREW Channel4 · A",
    "c4-rust": "KREW Channel4 · B Rust",
    "c4-subset": "KREW Channel4 · C 39,840",
    "large-rust": "KREW Channel4 · B2 전체",
    "large-subset": "KREW Channel4 · D 72,480",
    "cuts-A": "KREW Channel4 · 기준 0.45/0.75",
    "cuts-C": "KREW Channel4 · 변경 0.33/0.60",
}


def paired_times(data, names, labels, *, tag):
    """Count every question once. Average its two completion times before ranking."""
    series = {}
    for arm in names:
        timers = [run["timed"] for run in data["runs"] if run["arm"] == arm]
        ev.check(len(timers) == 2, "Expected forward and reverse times")
        for sample in timers:
            answer_time.response.match(sample, labels)
        series[tag + arm] = (
            labels,
            [
                (left["total_ns"] + right["total_ns"]) / 2e6
                for left, right in zip(*timers, strict=True)
            ],
        )
    return series


def controlled_mtp(panel, git, labels):
    import compact_mtp_check as mtp

    args = argparse.Namespace(
        records=panel / "lowbit",
        panel=panel / "holdout",
        parity=panel / "parity-model",
        micro=panel / "microscale",
        git=git,
    )
    refs = mtp.references(args, "channel4")
    ev.check(refs[2]["results"] == labels, "Channel4 grading changed")
    clocks = {}
    for name, tag, prefix in (
        ("compact-mtp", "c4-", mtp.PREFIX),
        ("compact-large", "large-", mtp.LARGE),
    ):
        data = ev.read(panel / name / "channel4.json")
        measured = mtp.audit(data, refs, "channel4", git, prefix=prefix)
        clocks.update(
            paired_times(data, mtp.arms("channel4", prefix=prefix), labels, tag=tag)
        )
        check_averages(clocks, measured, tag)
    import threshold_answers_check as limits

    args.folder = panel / "draft-threshold"
    prior = limits.pilot(args, refs)
    data = ev.read(args.folder / "answers.json")
    measured = limits.audit(data, refs, prior, git)["summary"]
    clocks.update(threshold_times(data, labels, limits.ORDER))
    check_averages(clocks, measured, "cuts-")
    ev.check(clocks.keys() == MTP.keys(), "Unexpected MTP comparison")
    return clocks


def threshold_times(data, labels, order):
    rows = []
    for row, arm in zip(data["runs"], order, strict=True):
        ev.check(
            row["arm"] == "rust" and row["preflight"]["condition"] == arm,
            "Changed confidence cutoff group",
        )
        rows.append({"arm": arm, "timed": row["timed"]})
    return paired_times({"runs": rows}, dict.fromkeys(order), labels, tag="cuts-")


def check_averages(clocks, measured, tag):
    for arm, stats in measured.items():
        ev.check(
            math.isclose(
                sum(clocks[tag + arm][1]) / 500, stats["pooled"]["all"]["wall_seconds"]
            ),
            "Changed paired clock average",
        )


EXPERTS = {
    "serial-channel4": "KREW Channel4 · 층별",
    "serial-expert4": "KREW expert4 · 전문가별",
    "serial-expert35": "KREW expert35 · 전문가별",
}


def serial_experts(summary, rows, labels):
    """Use paired clocks for the identical draft width, including a fresh Channel4."""
    ev.check(rows["channel4"][0] == labels, "Different Channel4 answers")
    result = {"serial-" + k: v for k, v in rows.items()}
    ev.check(
        result.keys() == EXPERTS.keys() and rows.keys() == summary.keys(),
        "Missing expert run",
    )
    check_averages(result, summary, "serial-")
    return result


SPECTRAL = {
    "variance4": "KREW Variance4 · 분산",
    "spectral4": "KREW Spectral4 · 특잇값",
}


def spectral_series(panel, git, baseline):
    """Compare the two locked weight-only allocations against their original anchor."""
    from types import SimpleNamespace

    import spectral_eval_check as source

    a = SimpleNamespace(inputs=panel, folder=panel / "spectral", git=git, regrade=None)
    refs, weights, channel, aliases = source.control(a)
    ev.check(
        set(SPECTRAL) == set(source.PROFILES)
        and all(aliases.get(k, k) == k for k in SPECTRAL),
        "Expected distinct variance and spectral allocations",
    )
    result = {}
    for k in ("channel4", *SPECTRAL):
        _, _, d, _, _ = source.source(
            a, refs, channel if k == "channel4" else weights, k
        )
        rows, clocks = d["results"], d["timed"]
        answer_time.response.match(clocks, rows)
        series = rows, [x["total_ns"] / 1e6 for x in clocks]
        if k == "channel4":
            ev.check(series == baseline, "Channel4 measurements do not match")
        else:
            result[k] = series
    return result


def aggregate(folder, panel, git):
    """Compute distribution statistics for the same serial response clocks."""
    original = qwengine_paths.NAMES | qwengine_paths.EXTRA
    names = original | LAYOUTS | MTP | EXPERTS | SPECTRAL
    series = qwengine_paths.collect(folder, panel, git, add_bloomery=True)
    extra, _ = blend_paired.collect(panel, panel, tuple(LAYOUTS), git)
    for k in ("reference", *blend_paired.BASES):
        ev.check(extra[k] == series[k], "Different controls for mixed models")
    series.update({k: extra[k] for k in LAYOUTS})
    series.update(spectral_series(panel, git, series["channel4"]))
    series.update(controlled_mtp(panel, git, series["channel4"][0]))
    import expert_serial_check

    series.update(
        serial_experts(
            *expert_serial_check.report(panel / "expert-serial", panel, git),
            series["channel4"][0],
        )
    )
    rows = [
        {
            "path": k,
            "task": task,
            **answer_time.measure(series["reference"][0], *series[k], task),
        }
        for k in names
        for task in TASKS
    ]
    data = records(rows, names)
    historical = records(read(folder / "paths.csv"), original)
    for task, profiles in historical.items():
        for k, values in profiles.items():
            ev.check(data[task][k] == values, "Historical answer times changed")
    return names, data, series


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    p.add_argument("--git", action="store_true")
    a = p.parse_args()
    source = ROOT / "bloomery"
    names, data, series = aggregate(source, ROOT, a.git)
    update(
        ROOT.parent / "compare.html",
        names,
        MODES,
        data,
        read(source / "nvfp4-changes.csv"),
        series,
        write=a.write,
    )
    print(f"Checked {len(names)} paths across {len(TASKS)} panels and all NVFP4 pairs")


if __name__ == "__main__":
    main()
