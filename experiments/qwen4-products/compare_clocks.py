"""Build an offline view of paired product clocks from the audited CSV ledgers.

No model output or JavaScript from a submitted app is interpreted. A clock
record points at a numbered data row of a content-addressed source. Keep the
integer ticks intact through the browser's final rounding operation.
"""

import argparse
import base64
import csv
import hashlib
import io
import itertools
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPORT = HERE.parents[1] / "reports/qwen4-gb10"
PAGE = REPORT / "trial-times.html"
DATA = '<script type="application/json" id="measurements">'
SCRIPT = "<script>"
APPS = ("bench", "trip", "stock")
PHASES = ("first", "change", "repair", "handoff")
ARMS = ("bf16", "w3", "channel4")
ALL = (*ARMS, "native", "sparkles", "hibana")
POLICIES = ("answer", "prompt", "code")
SELECT = ("float32", "bfloat16", "rust")
SOURCES = (
    ("replay", "product-updates/replays.csv", 36),
    ("base", "product-updates/bf16-pairs.csv", 12),
    ("edit", "code-edits/requests.csv", 216),
    ("energy", "product-energy/requests.csv", 90),
    ("pick", "product-choices/requests.csv", 216),
    ("form", "product-patches/requests.csv", 24),
)


def check(ok, message):
    if not ok:
        raise ValueError(message)


def num(v, *, zero=False):
    check(
        re.fullmatch(r"(?:0|[1-9][0-9]*)", v)
        and int(v) < 2**53
        and (zero or int(v) > 0),
        "Invalid tick or counter",
    )
    return int(v)


def source(path, count):
    raw = path.read_bytes()
    buf = io.StringIO(raw.decode(), newline="")
    reader = csv.DictReader(buf)
    cols = reader.fieldnames
    check(cols and len(set(cols)) == len(cols), "Duplicate field")
    rows = list(reader)
    check(
        len(rows) == count
        and all(None not in r and None not in r.values() for r in rows),
        "Ledger size or columns",
    )
    return rows, hashlib.sha256(raw).hexdigest()


def mode(q, arm, app, phase, round_id, opt, prompt, tokens, ticks, **extra):
    m = num(ticks)
    metrics = {"model": m}
    for k, v in extra.items():
        metrics[k] = num(v, zero=k in ("browser", "points"))
    if "first" in metrics:
        check(0 < metrics["first"] < m, "First token outside generation")
        metrics["rest"] = m - metrics["first"]
    if "browser" in metrics:
        metrics["both"] = m + metrics["browser"]
    if "outer" in metrics:
        check(m <= metrics["outer"], "Outer clock shorter than generation")
    if "wall" in metrics:
        check(
            metrics["wall"] >= metrics["outer"] + metrics["browser"],
            "Overlapping phases",
        )
    return dict(
        line=q,
        arm=arm,
        app=app,
        phase=phase,
        rep=round_id,
        method=opt,
        prompt=num(prompt),
        tokens=num(tokens),
        **metrics,
    )


def read_group(tag, rows):
    for i, r in enumerate(rows, 1):
        app = r.get("app", r.get("case"))
        check(app in APPS, "Unknown product")
        if tag in ("base", "replay"):
            phase = (
                "handoff"
                if not r["turn"]
                else {"1": "first", "2": "change", "3": "repair"}[r["turn"]]
            )
            if tag == "base":
                check(
                    r["phase"] == ("handoff" if phase == "handoff" else "development"),
                    "Phase mismatch",
                )
                for k in ("native", "krew"):
                    yield mode(
                        i,
                        "bf16",
                        app,
                        phase,
                        1,
                        k,
                        r["input_tokens"],
                        r["output_tokens"],
                        r[k + "_model_ns"],
                        first=r[k + "_first_token_ns"],
                        browser=r[k + "_test_ns"],
                        points=r["passed"],
                        checks=r["checks"],
                    )
            else:
                for k in ("original", "repeated"):
                    yield mode(
                        i,
                        r["profile"],
                        app,
                        phase,
                        1,
                        k,
                        r["input_tokens"],
                        r["output_tokens"],
                        r[k + "_ns"],
                        first=r[k + "_first_ns"],
                    )
        elif tag in ("pick", "edit"):
            extras = {"raw": r["raw_ns"]} if tag == "pick" else {}
            yield mode(
                i,
                r["profile"],
                app,
                r["phase"],
                num(r["round"]),
                r.get("mode", r.get("rule")),
                r.get("in_tokens", r.get("input_tokens")),
                r["tokens"],
                r["total_ns"],
                first=r["first_ns"],
                outer=r["outer_ns"],
                **extras,
            )
        elif tag == "energy":
            yield mode(
                i,
                r["process"],
                app,
                "handoff",
                num(r["round"]),
                r["rule"],
                r["input_tokens"],
                r["tokens"],
                r["engine_ns"],
                outer=r["outer_ns"],
                mj=r["mj"],
            )
        else:
            check(
                tag == "form"
                and r["accepted"] in ("True", "False")
                and (r["accepted"] == "True") == (int(r["points"]) == 22),
                "Invalid disposition",
            )
            yield mode(
                i,
                r["arm"],
                app,
                "ticket",
                1,
                r["way"],
                r["prompt"],
                r["tokens"],
                r["model_ns"],
                wall=r["wall_ns"],
                outer=r["outer_ns"],
                raw=r["raw_ns"],
                browser=r["test_ns"],
                points=r["points"],
                checks="22",
            )


def grid(tag):
    if tag == "base":
        return itertools.product(("bf16",), APPS, PHASES, (1,), ("native", "krew"))
    if tag == "replay":
        return itertools.product(
            (*ARMS, "native"), APPS, PHASES[:3], (1,), ("original", "repeated")
        )
    if tag == "form":
        return itertools.product(
            ALL, ("bench", "stock"), ("ticket",), (1,), ("file", "patch")
        )
    if tag == "energy":
        return itertools.chain(
            itertools.product(ALL, APPS, ("handoff",), (1, 2), ("original",)),
            itertools.product(
                ["edit-" + s for s in ARMS], APPS, ("handoff",), (1, 2), POLICIES
            ),
        )
    return itertools.product(
        ARMS, APPS, PHASES, (1, 2), POLICIES if tag == "edit" else SELECT
    )


def verify(tag, rows):
    cols = ("arm", "app", "phase", "rep", "method")
    keys = [tuple(row[k] for k in cols) for row in rows]
    check(
        len(rows) == len(set(keys)) and set(keys) == set(grid(tag)),
        "Missing or repeated clock",
    )
    sizes = {}
    for key, row in zip(keys, rows, strict=True):
        if tag != "form":
            a = (row["prompt"], row["tokens"])
            check(
                sizes.setdefault(key[:3], a) == a, "Paired input/output sizes changed"
            )
        if "points" in row:
            check(row["points"] <= row["checks"], "Bad grade")
    return dict(zip(keys, rows, strict=True))


def file_clock(points, pairs, clocks):
    """Join the second timing boundary by request, never by display order."""
    index = {row["attempt"]: (i, row) for i, row in enumerate(clocks, 1)}
    check(len(index) == len(clocks), "Repeated file key")
    for r in points:
        profile = "native" if r["method"] == "native" else "bf16"
        phase = r["phase"]
        app = r["app"]
        path = (
            f"product-updates/{profile}/{app}"
            if phase == "handoff"
            else f"products/{profile}/{app}/r{PHASES.index(phase) + 1}"
        )
        check(path in index, "Missing original file key")
        pos, clock = index[path]
        source = pairs[r["line"] - 1]
        elapsed = num(clock["until_response_ns"])
        check(
            num(clock["model_ns"]) == r["model"]
            and clock["response_sha256"] == source["response_sha256"]
            and elapsed - num(clock["outside_model_ns"]) == r["model"]
            and num(clock["response_write_ns"])
            - num(clock["directory_birth_ns"], zero=True)
            == elapsed,
            "Mismatch in original file timing",
        )
        r.update(saved=elapsed, diskLine=pos)


def build(root, through="form"):
    data = {}
    ledgers = {}
    pairs = None
    for tag, path, count in SOURCES:
        raw, digest = source(root / path, count)
        if tag == "base":
            pairs = raw
        rows = list(read_group(tag, raw))
        ledgers[tag] = verify(tag, rows)
        data[tag] = {"file": path, "sha": digest, "records": rows}
        if tag == through:
            break
    check("base" in data and through in data, "Incomplete inputs")
    # The two pre-existing independent CSVs overlap on nine paired requests.
    for app, phase, side in itertools.product(APPS, PHASES[:3], ("native", "krew")):
        a = ledgers["base"]["bf16", app, phase, 1, side]
        b = ledgers["replay"][
            "native" if side == "native" else "bf16", app, phase, 1, "original"
        ]
        check(
            all(a[x] == b[x] for x in ("prompt", "tokens", "model", "first")),
            "Different original clock",
        )
    f = "product-file-times.csv"
    times, stamp = source(root / f, 71)
    file_clock(data["base"]["records"], pairs, times)
    data["base"]["writes"] = {"file": f, "sha": stamp}
    if "pick" in ledgers:
        for k, b in ledgers["pick"].items():
            v = ledgers["edit"][(*k[:-1], "code")]
            check(
                (v["prompt"], v["tokens"]) == (b["prompt"], b["tokens"]),
                "Selector workload changed",
            )
    for tag in ("energy", "edit", "pick"):
        if tag not in ledgers:
            continue
        for k, b in ledgers[tag].items():
            if k[0].removeprefix("edit-") not in ("bf16", "native"):
                continue
            a = ledgers["base"]["bf16", k[1], k[2], 1, "krew"]
            check(
                (a["prompt"], a["tokens"]) == (b["prompt"], b["tokens"]),
                "BF16 pair changed",
            )
    return data


def render(template, data):
    check(template.count(SCRIPT) == template.count(DATA) == 1, "Script boundary")
    header, tail = template.split(DATA)
    _, end = tail.split("</script>", 1)
    js = end.split(SCRIPT)[1].split("</script>")[0]
    h = base64.b64encode(hashlib.sha256(js.encode()).digest()).decode()
    header, n = re.subn("'sha256-[^']+'", "'sha256-" + h + "'", header)
    check(n == 1, "Expected script digest")
    text = json.dumps(data, separators=(",", ":"), allow_nan=False)
    for c in "<>&":
        text = text.replace(c, rf"\u{ord(c):04x}")
    return header + DATA + text + "</script>" + end


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=REPORT / "gb10-01")
    p.add_argument("--page", type=Path, default=PAGE)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--write", action="store_true")
    g.add_argument("--export", type=Path)
    p.add_argument("--through", choices=[s[0] for s in SOURCES[1:]], default="form")
    args = p.parse_args()
    check(
        args.through == "form" or args.export,
        "Partial view must be exported separately",
    )
    data = build(args.data, args.through)
    template = args.page.read_text()
    page = render(template, data)
    if args.export:
        with args.export.open("x") as f:
            f.write(page)
    elif args.write:
        args.page.write_text(page)
    else:
        check(page == template, "Stale trial times")
    print("Verified trial times", {k: len(v["records"]) for k, v in data.items()})


if __name__ == "__main__":
    main()
