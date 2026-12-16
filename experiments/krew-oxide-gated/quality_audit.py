"""Offline audit of paired Qwen4 answers and a cluster-paired confidence interval."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from statistics import median

import community_quality as trial
import trace_audit

probe = trial.probe
require = trial.require
LOW = probe.ROOT / "kernels" / trial.PACKAGES[0]
sys.path.insert(0, str(LOW))

import answer_time
import evidence as ev
import final_summary
import holdout
import paired

COMMIT = "2c17758c6724ffe74eb0df29f5b791003bc1c7e5"
MODES = ("ordered", "ordinary")
PROFILE = "community-rs-"


def prefixes(rows, control, prefix):
    require(len(rows) == len(control) == len(prefix) == 450, "Incomplete scores")
    for row, ref, n in zip(rows, control, prefix, strict=True):
        equal = row["output_sha256"] == ref["output_sha256"]
        require(
            type(n) is int
            and 0 <= n <= min(row["length"], ref["length"])
            and (n == row["length"] == ref["length"]) == equal,
            "Inconsistent output prefix",
        )
        if not equal:
            require(
                n < min(row["length"], ref["length"]),
                "Cannot extend a completed greedy sequence",
            )
        else:
            require(
                (row["eos"], row["correct"]) == (ref["eos"], ref["correct"]),
                "Changed grade without changing output",
            )
        if row["logits_sha256"] == ref["logits_sha256"]:
            require(row == ref, "Changed decision despite identical logits")


def describe(rows, control, prefix):
    pairs = list(zip(control, rows, strict=True))
    same = lambda a, b: a["output_sha256"] == b["output_sha256"]
    common = sum(same(a, b) for a, b in pairs)
    won = sum(not a["correct"] and b["correct"] for a, b in pairs)
    lost = sum(a["correct"] and not b["correct"] for a, b in pairs)
    both = sum(a["correct"] and b["correct"] and not same(a, b) for a, b in pairs)
    neither = sum(
        not a["correct"] and not b["correct"] and not same(a, b) for a, b in pairs
    )
    shifted = [n + 1 for (x, y), n in zip(pairs, prefix, strict=True) if not same(x, y)]
    actual = sum(x["correct"] for x in rows)
    baseline = sum(x["correct"] for x in control)
    require(
        common + won + lost + both + neither == len(rows)
        and actual - baseline == won - lost,
        "Inconsistent joint grade",
    )
    count = sum(x["length"] for x in rows)
    return {
        "questions": len(rows),
        "tokens": count,
        "logits": count * 248320,
        "matched_logits": sum(
            a["logits_sha256"] == b["logits_sha256"] for a, b in pairs
        ),
        "same_output": common,
        "both_correct_changed": both,
        "both_wrong_changed": neither,
        "gained": won,
        "lost": lost,
        "correct": actual,
        "baseline": baseline,
        "first_token_changes": shifted.count(1),
        "median_first_change": median(shifted) if shifted else None,
        "finished": sum(x["eos"] for x in rows),
        "original_finished": sum(x["eos"] for x in control),
    }


def interval(rows, control):
    before, b = answer_time.cluster(control, [0] * len(control))
    after, a = answer_time.cluster(rows, [0] * len(rows))
    require(before == after and len(before) == 350, "Missing translation pairs")
    delta = [x[0] - y[0] for x, y in zip(a, b, strict=True)]
    counts = Counter(k[0] for k in before)
    sizes = [counts[k] for k in sorted(counts)]
    sample = [
        100 * sum(map(delta.__getitem__, ids)) / len(rows)
        for ids in paired.draws(sizes, paired.REPEATS, paired.SEED)
    ]
    return {
        "clusters": len(delta),
        "draws": paired.REPEATS,
        "seed": paired.SEED,
        "difference_pp": 100 * sum(delta) / len(rows),
        "interval95_pp": paired.interval(sample),
    }


def grades(method, run, baseline, private=None, model=None):
    ctrl = baseline["results"]
    panel = {
        "profile": PROFILE + method,
        "revision": run["checkpoint"],
        "protocol": run["protocol"],
        "results": run["results"],
    }
    rows = panel["results"]
    holdout.validate(panel, baseline)
    if method == "ordered":
        require(
            rows == ctrl, "Ordered gate changed an answer, grade or full logit trace"
        )
    prefix = run["common_prefix"]
    prefixes(rows, ctrl, prefix)
    if private is not None:
        reference = ev.read(private / "holdout/reference.json")
        actual = ev.read(private / "holdout" / (panel["profile"] + ".json"))
        for x, y, r, s, n in zip(reference, actual, ctrl, rows, prefix, strict=True):
            require(
                ev.fingerprint(x) == r["output_sha256"]
                and ev.fingerprint(y) == s["output_sha256"]
                and trial.overlap(x, y) == n,
                "Different private tokens or first change",
            )
        if model:
            final_summary.regrade(model, private, panel)
    out = {"all": describe(rows, ctrl, prefix)}
    for key in holdout.LIMITS:
        subset = [
            (row, x, n)
            for row, x, n in zip(rows, ctrl, prefix, strict=True)
            if row["task"] == key
        ]
        out[key] = describe(*zip(*subset, strict=True))
    out["paired"] = interval(rows, ctrl)
    out["sensitivity"] = sensitivity(rows, ctrl)
    return out


def sensitivity(rows, control):
    """Exploratory checks. Never replace the registered primary endpoint."""

    def contrast(pairs, metric):
        prior = [bool(x[metric]) for x, _ in pairs]
        current = [bool(y[metric]) for _, y in pairs]
        return {
            "reference": sum(prior),
            "candidate": sum(current),
            "lost": sum(a and not b for a, b in zip(prior, current, strict=True)),
            "gained": sum(b and not a for a, b in zip(prior, current, strict=True)),
        }

    def choice(row):
        values = row["option_logits"]
        best, second = sorted(values, reverse=True)[:2]
        return values.index(best), best - second

    result = {}
    for task in holdout.LIMITS:
        pairs = [
            (x, y) for x, y in zip(control, rows, strict=True) if x["task"] == task
        ]
        data = result[task] = {}
        if task == "kmmlu":
            for name in ("choice", "first"):
                data[name] = contrast(pairs, name)
            data["changed_leading"] = sum(x["letter"] != y["letter"] for x, y in pairs)
            # Bounds are in original BF16 letter logits, without any
            # comparison to non-letter tokens in the same vocabulary.
            margins = (
                ("tie", lambda v: v == 0),
                ("up_to_025", lambda v: 0 < v <= 0.25),
                ("up_to_1", lambda v: 0.25 < v <= 1),
                ("larger", lambda v: v > 1),
            )
            count = 0
            bins = data["margins"] = {}
            for label, match in margins:
                sel = [(x, y) for x, y in pairs if match(choice(x)[1])]
                count += len(sel)
                bins[label] = {
                    "questions": len(sel),
                    "top_letter_changed": sum(
                        choice(x)[0] != choice(y)[0] for x, y in sel
                    ),
                    "grade_changed": sum(x["correct"] != y["correct"] for x, y in sel),
                }
            require(count == len(pairs), "Bad margins")
        else:
            for name in ("last_number", "tagged", "eos"):
                data[name] = contrast(pairs, name)
            for key, flag in (("lost", True), ("gained", False)):
                other = [
                    y if flag else x
                    for x, y in pairs
                    if x["correct"] == flag and y["correct"] != flag
                ]
                incomplete = sum(not x["eos"] for x in other)
                untagged = sum(x["eos"] and not x["tagged"] for x in other)
                data[key] = {
                    "incomplete": incomplete,
                    "missing_format": untagged,
                    "wrong_tagged_value": len(other) - incomplete - untagged,
                    "last_number_correct": sum(x["last_number"] for x in other),
                }
    return result


def setup(run, mode, trace, baseline):
    require(
        run["method"] == mode
        and run["checkpoint"] == ev.REVISION
        and run["model"] == baseline["model"]
        and run["control"] == baseline["verified"]
        and run["trace"] == trace["verified"]
        and run["kernels"] == "0.19.1"
        and run["torch"] == "2.14.1+cu130"
        and run["gpu"] == "NVIDIA GB10",
        "Unexpected model, runtime, method or control",
    )
    cases = trace["model"]["cases"]
    require(
        run["fixed"]
        == trial.stamp({k: case[mode]["trace"] for k, case in cases.items()}),
        "Failed direct-model cross-check",
    )
    require(
        run["setup"]["capture"] >= 30
        and run["setup"]["host"] >= 60
        and run["calls"] == {"host": 13500},
        "Missing prompt gates or new capture during evaluation",
    )


def audit(folder, git, private=None, model=None):
    trace_audit.audit(folder, git)
    trace = ev.read(folder / "trace.json")
    baseline = ev.read(trial.PANEL)
    require(
        baseline["verified"]
        == ev.fingerprint({k: v for k, v in baseline.items() if k != "verified"}),
        "Changed original answers",
    )
    versions = ev.read(probe.DEFAULT.parent / "oxide-gated.json")["env"]["packages"]
    packages = {k: versions[k] for k in trial.PACKAGES}
    runner = trace_audit.source(Path(trial.__file__), COMMIT, git)
    sources = {
        name: trace_audit.source(LOW / name, trace_audit.MODEL_COMMIT, git)
        for name in trial.FILES
    }
    summary = {}
    for method in MODES:
        doc = ev.read(folder / (method + ".json"))
        trace_audit.evidence.check_metadata(doc, True, trace["sources"])
        run = doc["quality"]
        require(
            doc["files"] == trace["files"]
            and run["packages"] == packages
            and doc["runner"] == runner
            and run["sources"] == sources,
            "Different library or measurement source",
        )
        setup(run, method, trace, baseline)
        summary[method] = grades(method, run, baseline, private, model)
    return summary


def chart(data):
    """A row is a partition. The final three rows split the ordinary gate by task."""
    ink, note, white = "#123149", "#44647B", "#FCFEFF"
    colors = ("#90AABD", "#3154A1", "#087462", "#AD472E")
    n = data["ordinary"]["all"]
    desc = (
        f"전용 게이트는 450개 토큰열을 모두 유지했다. 일반 조합은 {n['same_output']}개가 일치하고 "
        f"{n['gained']}개를 새로 맞히고 {n['lost']}개를 놓쳤다."
    )
    nodes = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1160" height="562" viewBox="0 0 1160 562" role="img" aria-labelledby="title desc">',
        '<title id="title">게이트 변경과 Qwen 4의 문항별 정오 변화</title>',
        f'<desc id="desc">{desc}</desc>',
        '<g font-family="DejaVu Sans, Noto Sans CJK KR, Apple SD Gothic Neo, sans-serif">',
    ]

    def rect(x, y, w, h, color):
        nodes.append(
            f'<rect x="{x:.3f}" y="{y}" width="{w:.3f}" height="{h}" fill="{color}"/>'
        )

    def label(x, y, msg, size=18, shade=ink, center=False, strong=False):
        anchor = "middle" if center else "start"
        nodes.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{shade}" text-anchor="{anchor}" font-weight="{700 if strong else 400}">{msg}</text>'
        )

    rect(0, 0, 1160, 562, white)
    rect(0, 0, 9, 562, colors[1])
    label(34, 46, "게이트를 바꾼 뒤 답과 점수가 어떻게 달라졌나", 29, strong=True)
    label(
        35,
        80,
        "Qwen4-35B-A3B  ·  GB10 한 대  ·  같은 문항을 원본 Transformers와 대조",
        18,
        note,
    )
    for x, c, h in zip(
        (35, 244, 584, 810),
        colors,
        ("토큰열 일치", "토큰열 변경, 정오 유지", "오답 → 정답", "정답 → 오답"),
        strict=True,
    ):
        rect(x, 106, 17, 17, c)
        label(x + 26, 121, h, 17, ink)
    rect(25, 145, 1110, 46, "#E4EEF6")
    centers = (664, 764, 852, 936, 1055)
    label(36, 175, "게이트와 문항", 17, strong=True)
    label(252, 175, "문항별 비중", 17, strong=True)
    for i, h in enumerate(("일치", "유지", "맞힘", "놓침", "정답 수")):
        label(centers[i], 175, h, 17, ink if i not in (2, 3) else colors[i], True, True)
    for i, (title, row) in enumerate(
        (
            ("전용 게이트 전체", data["ordered"]["all"]),
            ("일반 조합 전체", n),
            ("한국어 객관식", data["ordinary"]["kmmlu"]),
            ("한국어 수학", data["ordinary"]["ko"]),
            ("영어 수학", data["ordinary"]["en"]),
        )
    ):
        total = row["questions"]
        values = (
            row["same_output"],
            row["both_correct_changed"] + row["both_wrong_changed"],
            row["gained"],
            row["lost"],
        )
        require(sum(values) == total, "Answer groups overlap")
        y = 227 + i * 53 + (17 if i >= 2 else 0)
        if i == 1:
            rect(25, y - 32, 1110, 48, "#EEF5FA")
        if i == 2:
            rect(25, y - 43, 1110, 2, "#CBDCE9")
        label(36 + (18 if i >= 2 else 0), y, title, 18, ink, False, i < 2)
        x = 252
        for j, (value, c) in enumerate(zip(values, colors, strict=True)):
            length = 348 * value / total
            if length:
                rect(x, y - 20, length, 23, c)
            x += length
            label(centers[j], y, value, 19, c if j >= 2 else ink, True, i < 2)
        label(centers[-1], y, f"{row['correct']} / {total}", 19, ink, True, i < 2)
    ci = data["ordinary"]["paired"]
    lo, hi = ci["interval95_pp"]
    label(
        35,
        511,
        f"일반 조합의 정답률 차이 {ci['difference_pp']:+.2f}%p   ·   짝지은 95% 구간 {lo:+.2f} ~ {hi:+.2f}%p",
        18,
        ink,
        False,
        True,
    )
    label(
        35,
        541,
        "아래 세 행은 일반 조합의 과제별 내역이다. 같은 문제의 한글과 영문은 한 쌍으로 재표집했다.",
        16,
        note,
    )
    return "\n".join([*nodes, "</g></svg>", ""])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=probe.DEFAULT)
    p.add_argument("--git", action="store_true")
    p.add_argument("--private", type=Path)
    p.add_argument("--model", type=Path)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    require(not a.model or a.private, "Regrading requires private tokens")
    result = audit(a.folder, a.git, a.private, a.model)
    path = a.folder / "quality.json"
    if a.write:
        path.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
    else:
        require(result == ev.read(path), "Changed quality summary")
    art = a.folder / "gate-outcomes.svg"
    if a.write:
        art.write_text(chart(result))
    else:
        require(art.read_text() == chart(result), "Changed grade chart")
    print(json.dumps(result, indent=2))
