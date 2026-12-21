"""Print the principal PR comparisons from the committed GB10 evidence.

Uses the Python standard library only. See verify.py --focus summary for the
individual experiments' full validators, including source history with --git.
"""

import hashlib
import json
import math
from pathlib import Path
from statistics import median

DATA = Path(__file__).resolve().parent / "gb10-01"
VOCAB = 248_320
PARAMETERS = 55_964_637_040  # The same state_dict denominator as budgets.py.


def read(name):
    return json.loads((DATA / f"{name}.json").read_bytes())


def check(ok, what):
    if not ok:
        raise ValueError(what)


def matches(row, record):
    return row["length"] == record["output_tokens"] and all(
        row[k] == record[k] for k in ("ids_sha256", "output_sha256", "eos")
    )


def elapsed(answers, timed, proof=None):
    """Join a timed pass to its untimed proof, including capped and wrong answers."""
    check(len(answers) == 450, "Incomplete panel")
    if proof is not None:
        check(len(proof) == len(answers), "Proof count")
    total = 0
    for i, (row, clock) in enumerate(zip(answers, timed, strict=True)):
        check(matches(row, clock), f"Timed sequence {i}")
        if proof is not None:
            check(
                matches(row, proof[i])
                and row["logits_sha256"] == proof[i]["logits_sha256"],
                f"Logit proof {i}",
            )
        check(
            0 < clock["first_ns"] <= clock["last_ns"] <= clock["total_ns"],
            f"Time order {i}",
        )
        total += clock["total_ns"]
    return total / 1e9


def changes(ref, answers):
    gains = losses = equal = 0
    for a, b in zip(ref, answers, strict=True):
        check(
            all(a[k] == b[k] for k in ("task", "subject", "row", "ids_sha256")),
            "Different questions",
        )
        gains += b["correct"] and not a["correct"]
        losses += a["correct"] and not b["correct"]
        equal += a["output_sha256"] == b["output_sha256"]
    return sum(a["correct"] for a in answers), gains, losses, equal


def routed_times(scalar, expanded, mtp):
    """Compare all answers and final caches before adding any generation times."""

    def stamp(value):
        return hashlib.sha256(
            json.dumps(value, sort_keys=True, allow_nan=False).encode()
        ).hexdigest()

    check(
        len(scalar["results"]) == 450
        and expanded["mode"] == "expanded"
        and mtp["mode"] == "mtp",
        "Missing W4 panel",
    )
    for item in (expanded, mtp):
        check(
            item["scalar"] == scalar["verified"]
            and item["weights"] == scalar["weights"]
            and item["host"] == scalar["host"],
            "Wrong W4 control",
        )
    clocks = ([], [], [])
    for i, (answer, cache, length, t, d, m) in enumerate(
        zip(
            scalar["results"],
            scalar["cache"],
            scalar["prompts"],
            scalar["seconds"],
            expanded["rows"],
            mtp["rows"],
            strict=True,
        )
    ):
        check(
            i == d["index"] == m["index"]
            and length == d["prompt"] == m["prompt"]
            and stamp([answer, cache]) == d["digest"] == m["digest"],
            f"W4 answer or state {i}",
        )
        for total, seconds in zip(clocks, [d["seconds"], t, m["seconds"]], strict=True):
            check(
                type(seconds) in (int, float) and 0 < seconds < math.inf,
                "Wrong W4 clock",
            )
            total.append(seconds)
    return tuple(math.fsum(clock) for clock in clocks)


def subject_totals(data, items):
    """Join every proof to its timed rerun, then pair the four models by input."""
    check(len(items) == 1000, "Expected ten new subjects")
    names = ("reference", "lossless", "parity", "packet")
    baseline = data["reference"]["proof"]
    check(
        data["lossless"]["proof"] == baseline,
        "Changed lossless answer, logits or cache",
    )
    totals = {}
    for name in names:
        d = data[name]
        check(d["route"] == name, "Changed model order")
        wins = losses = same = ns = tokens = score = 0
        for ref, row, t, item in zip(
            baseline, d["proof"], d["timed"], items, strict=True
        ):
            check(
                row["input"] == item[3]
                and all(t[k] == row[k] for k in ("input", "output", "tokens", "eos"))
                and 0 < t["first"] <= t["last"] <= t["total"],
                "Unpaired subject timing",
            )
            same += ref["output"] == row["output"]
            wins += row["correct"] and not ref["correct"]
            losses += ref["correct"] and not row["correct"]
            tokens += row["tokens"]
            score += row["correct"]
            ns += t["total"]
        totals[name] = score, wins, losses, same, ns / 1e9, tokens
    return totals


def new_subjects():
    plan = read("new-subjects/selection")
    data = {name: read(f"new-subjects/{name}") for name in plan["arms"]}
    results = subject_totals(data, plan["items"])
    correct, _, _, _, seconds, n = results["reference"]
    optimized = results["lossless"][4]
    yield f"새 한국어 10과목 1,000문항 · BF16 정답 {correct} · {seconds:,.2f} → {optimized:,.2f}초 · {seconds / optimized:.2f}배"
    yield f"  생성 ID {n:,}개, FP32 로짓 {n * VOCAB:,}개, 종료 시점의 캐시 일치"
    for name, label in (("parity", "패리티"), ("packet", "84기호")):
        score, gains, lost, same, sec, _ = results[name]
        yield f"  {label} · 정답 {score} (+{gains}/−{lost}) · BF16과 같은 출력 {same} · {sec:,.2f}초"


def family_check(original, expanded):
    """A change in comparison count only affects the multiplicity correction."""
    prior = original["effects"]
    more = expanded["effects"]
    additions = {"packet2", "packet3", "matrix84", "stripe84", "dual84"}
    check(
        original["tests"] == len(prior) == 17
        and expanded["tests"] == len(more) == 22
        and set(more) == set(prior) | additions
        and original["control"] == expanded["control"] == "ref"
        and original["rows"] == expanded["rows"] == 450
        and original["clusters"] == expanded["clusters"] == 350,
        "Wrong comparison family",
    )
    for name, old in prior.items():
        row = more[name]
        check(
            row == old | {"holm": row["holm"]} and old["holm"] <= row["holm"] <= 1,
            "Changed effect or invalid correction",
        )
    return more["mix2"]["holm"]


def product_totals(profile, runs, folder):
    """Rebuild the costs and acceptance counts from original request files."""
    measured = {}
    generated = []
    run = runs[profile]
    check(run["arm"] == profile and run["finished"], "Incomplete coding run")
    ns = tests = tokens = pts = released = 0
    order = []
    for case in ("bench", "trip", "stock"):
        marks = []
        for turn in (1, 2, 3):
            path = folder / profile / case / f"r{turn}"
            raw = (path / "tokens.json").read_bytes()
            result = (path / "browser" / "assessment.json").read_bytes()
            item = run["attempts"][len(order)]
            order.append((case, turn))
            data, verdict = json.loads(raw), json.loads(result)
            check(
                all(
                    (x["case"], x["turn"]) == (case, turn)
                    for x in (item, data, verdict)
                )
                and hashlib.sha256(raw).hexdigest() == item["raw"]
                and hashlib.sha256(result).hexdigest() == item["assessment"]
                and verdict["source"]
                == data["response"]
                == hashlib.sha256((path / "response.txt").read_bytes()).hexdigest(),
                "Changed product source",
            )
            elapsed_ns = data["timing"]["total_ns"]
            check(
                type(elapsed_ns) is int
                and elapsed_ns > 0
                and item["test_ns"] >= verdict["eval_ns"] > 0,
                "Product timing",
            )
            ns += elapsed_ns
            tests += item["test_ns"]
            tokens += len(data["output_ids"])
            values = list(verdict["passed"].values())
            check(
                len(values) == (14 if turn == 1 else 17)
                and all(type(b) is bool for b in values),
                "Product check count",
            )
            marks.append(sum(values))
            generated.append(
                (
                    data["request"],
                    data["response"],
                    data["output_ids"],
                    item.get("proof"),
                )
            )
            if turn == 2 and marks[-1] == 17:
                break
        measured[case] = marks
        pts += marks[-1]
        released += marks[-1] == 17
    check(len(run["attempts"]) == len(order), "Uncounted coding run")
    return (
        {
            "ns": ns,
            "browser_ns": tests,
            "attempts": len(order),
            "tokens": tokens,
            "released": released,
            "points": pts,
        },
        measured,
        generated,
    )


def products():
    roles = ("native", "bf16", "w3", "channel4", "sparkles", "hibana")
    runs = {k: read(f"products/{k}/run") for k in roles}
    summary = read("products/summary")["arms"]
    results = {}
    for k in roles:
        totals, marks, outputs = product_totals(k, runs, DATA / "products")
        check(
            all(summary[k]["totals"][key] == v for key, v in totals.items())
            and all(
                [row["passed"] for row in summary[k]["cases"][c]] == scores
                for c, scores in marks.items()
            ),
            "Stale coding results",
        )
        if k == "native":
            ref = outputs
            check(
                all(x[3] and x[3]["logits"] and x[3]["cache"] for x in ref),
                "Missing BF16 product evidence",
            )
        elif k == "bf16":
            check(outputs == ref, "Different BF16 product or proof")
        results[k] = totals
    a, b = results["native"], results["bf16"]
    yield f"코딩 · BF16 두 경로의 {a['attempts']}회 출력과 검증 일치 · 생성 {a['tokens']:,}토큰 · {a['ns'] / 1e9:,.3f} → {b['ns'] / 1e9:,.3f}초 · {a['ns'] / b['ns']:.2f}배"
    for k, r in results.items():
        yield f"  {k} · {r['attempts']}회 · 최종 {r['points']}/51 · 전체 통과 {r['released']}/3 · 모델 {r['ns'] / 1e9:,.3f}초 · 검사 포함 {(r['ns'] + r['browser_ns']) / 1e9:,.3f}초"


def report():
    base = read("holdout/reference")["results"]
    t0 = elapsed(base, read("response/reference")["requests"])
    full = read("attn-proj-evaluation/rust")
    t1 = elapsed(base, full["timed"], full["full"])
    tokens = sum(a["length"] for a in base)
    correct = sum(a["correct"] for a in base)
    yield f"BF16 · {len(base)}개 요청 · 정답 {correct} · 첫 토큰 포함 {t0:,.2f} → {t1:,.2f}초 · {t0 / t1:.2f}배"
    yield f"  생성 ID {tokens:,}개, FP32 로짓 {tokens * VOCAB:,}개에 대한 요청별 해시 일치"

    yield from new_subjects()
    yield from products()

    runs = read("attn-proj/summary")["runs"]
    check(
        "".join(r["method"] for r in runs) == "ABCDDCBA", "Unexpected projection order"
    )

    def rate(key):
        pair = [r for r in runs if r["method"] == key]
        return sum(r["decode_tokens"] for r in pair) / sum(r["decode_s"] for r in pair)

    before, after = rate("B"), rate("C")
    yield f"Rust 추가 투영 · 24개 입력 2회 · 디코딩 {before:.2f} → {after:.2f}토큰/초 · {after / before - 1:+.2%}"

    case = read("hf-grouped/summary")["bf16"]["cases"]["32768-table"]
    start, end = (32_257_000 / case[k]["median_ms"] for k in ("sparse", "combined"))
    yield f"BF16 · 32,257토큰 입력 · 첫 토큰까지 {start:,.0f} → {end:,.0f}토큰/초"
    for name, data in read("hf-value-http/summary").items():
        http = data["first"]["32768"]["http"]
        start, end = (http[k]["median_ms"] / 1000 for k in ("auto", "values8"))
        yield f"{name.upper()} · 32,768토큰 HTTP 첫 응답 중앙값 {start:.3f} → {end:.3f}초"

    ring = [r["result"] for r in read("expert-answers/ring-mid-draft")["answers"]]
    trial = read("h16-answers/ring-mid")
    seconds = elapsed(ring, trial["timed"], trial["full"])
    score, won, lost, same = changes(base, ring)
    yield f"W3 ring-mid · 정답 {score} (+{won}/−{lost}) · BF16과 같은 답 {same} · 분당 정답 {60 * score / seconds:.2f}개"

    h16 = read("h16-answers/parity-h16-proof")
    yield f"별도 W3 H16 · 정답 {h16['rates']['all']['correct']}/{h16['requests']}"

    wide, packed = read("mix23-model/mix2")["passes"][:2]
    check(wide["answers"] == packed["answers"], "Changed mix2 layout")
    score, won, lost, same = changes(base, [r["result"] for r in packed["answers"]])
    family = read("../quant-family")
    test = family["effects"]["mix2"]
    check(
        (score, won, lost, same)
        == tuple(test[k] for k in ("correct", "gained", "lost", "same_ids")),
        "Stale mix2 counts",
    )
    yield f"혼합 PLE 2 · 평균 {8 * packed['bytes'] / PARAMETERS:.5f}비트 · 정답 {score} (+{won}/−{lost}) · BF16과 같은 답 {same}"
    expanded = read("../quant-expanded")
    adjusted = family_check(family, expanded)
    yield f"  Holm 보정 p · 기존 {family['tests']}개 {test['holm']:.4f} · 탐색 {expanded['tests']}개 {adjusted:.4f} · 같은 답은 생성 ID가 모두 일치한 경우"

    w4 = read("mx-expert")["bits"]["4"]
    cases = list(w4["cases"].values())

    def hot(key):
        return median(median(c["block_us"][key]) for c in cases)

    cold = w4["rotate_us"]
    speed = median(cold["matched"]) / median(cold["native"])
    error = median(c["relative_output"] for c in cases)
    yield f"W4 한 전문가 · 1,024행 · 같은 W4를 미리 BF16으로 푼 경우 대비 반복 {hot('matched') / hot('native'):.2f}배, 순회 {speed:.2f}배 · BF16 대비 상대 오차 중앙값 {error:.2%}"

    w4_full = read("mx-routed/score")
    expanded, single, mtp = routed_times(
        w4_full, read("mx-routed/expanded"), read("mx-routed/mtp")
    )
    score, won, lost, same = changes(base, w4_full["results"])
    n = sum(x["length"] for x in w4_full["results"])
    yield f"W4 전문가 40층 · 정답 {score} (+{won}/−{lost}) · BF16과 같은 답 {same} · 같은 W4의 토큰 {n:,}개, 로짓 {n * VOCAB:,}개와 마지막 캐시 확인"
    yield f"  450문항 생성과 로짓 수집 · 복원 후 PyTorch 행렬곱 {expanded:,.2f}초 · CUDA Rust {single:,.2f}초 · MTP 추가 {mtp:,.2f}초"


if __name__ == "__main__":
    print("\n".join(report()))
