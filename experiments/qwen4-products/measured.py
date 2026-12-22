"""A separate live-use check for the six benchmark comparison tools.

All numbers come from original product requests. Ensure closely spaced
durations can still be distinguished after adding, filtering and reloading.
"""

import argparse
import json
import re
from decimal import Decimal
from pathlib import Path

import audit
import request_times
import tasks

CASES = (
    ("native", "bench", "원본"),
    ("bf16", "bench", "KREW BF16"),
    ("w3", "stock", "W3 재고"),
)
NAMES = ("기능 추가", "오류 수정")


def source_rows(root):
    data = []
    tokens = []
    for key, case, name in CASES:
        trials = audit.load(root / key / "run.json")["attempts"]
        for n in (2, 3):
            path = root / key / case / f"r{n}" / "tokens.json"
            trial = next(t for t in trials if t["case"] == case and t["turn"] == n)
            audit.check(trial["raw"] == audit.sha(path), "Unbound clock")
            d = audit.load(path)
            tokens.append(d)
            data.append(
                [
                    name + " " + NAMES[n - 2],
                    len(d["output_ids"]),
                    request_times.nanos(d["timing"]["total_ns"]),
                    key != "w3",
                ]
            )
    audit.check(
        all(
            tokens[i][k] == tokens[i + 2][k]
            for i in (0, 1)
            for k in ("input_ids", "output_ids", "response", "cache")
        ),
        "Wrong BF16 pairs",
    )
    audit.check(
        tokens[0]["output_ids"] != tokens[1]["output_ids"]
        and tokens[4]["output_ids"] == tokens[5]["output_ids"],
        "Different contrast",
    )
    return data


def expected(records, base):
    def rate(item):
        return Decimal(item[1]) / Decimal(item[2])

    return {
        "base": base[0],
        "count": len(records),
        "combined": format(
            Decimal(sum(t[1] for t in records)) / sum(Decimal(t[2]) for t in records),
            ".2f",
        ),
        "rows": [
            [
                row[0],
                row[2],
                format(rate(row), ".2f"),
                format(rate(row) / rate(base), ".2f"),
            ]
            for row in records
        ],
    }


def observe(page, records):
    import flows

    def num(loc):
        txt = loc.inner_text().strip().replace(",", "")
        flows.need(re.fullmatch(r"[0-9]+\.[0-9]{2}", txt) is not None, "number-format")
        return txt

    flows.expect_names(page, [r[0] for r in records])
    flows.num(page.locator("#count"), len(records))
    rows = []
    for name, _tokens, s, _exact in records:
        r = flows.find(page, name)
        parts = re.findall(
            r"(?<![0-9])(?:[0-9]+(?:,[0-9]{3})*)\.[0-9]+", r.inner_text()
        )
        values = [Decimal(tok.replace(",", "")) for tok in parts]
        visible = s if Decimal(s) in values else None
        rows.append([name, visible, num(r.locator(".rate")), num(r.locator(".ratio"))])
    selected = page.locator("#base").input_value()
    return {
        "base": selected,
        "count": len(records),
        "combined": num(page.locator("#rate")),
        "rows": rows,
    }


def compare(observed, reference):
    return {
        "data": all(
            a[:3] == b[:3]
            for a, b in zip(observed["rows"], reference["rows"], strict=True)
        )
        and observed["combined"] == reference["combined"]
        and observed["count"] == reference["count"],
        "base": observed["base"] == reference["base"],
        "ratios": [r[3] for r in observed["rows"]] == [r[3] for r in reference["rows"]],
    }


def steps(rows):
    return {
        "added": expected(rows, rows[0]),
        "changed": expected(rows, rows[1]),
        "filtered": expected(rows[:4], rows[1]),
        "restored": expected(rows, rows[1]),
    }


def probe(browser, body, rows, image, inspect=None):
    from playwright.sync_api import Error, TimeoutError

    import acceptance
    import flows

    ctx = browser.new_context(
        viewport={"width": 1360, "height": 920},
        locale="ko-KR",
        timezone_id="Asia/Seoul",
        reduced_motion="reduce",
        color_scheme="light",
        service_workers="block",
        accept_downloads=False,
        permissions=[],
    )
    errors = []
    try:
        page = ctx.new_page()
        page.set_default_timeout(2500)

        def request(route, _request=None):
            q = route.request
            if (
                q.url != acceptance.ORIGIN
                or q.method != "GET"
                or q.frame != page.main_frame
                or q.resource_type != "document"
            ):
                errors.append("network")
                route.abort()
            else:
                route.fulfill(
                    body=body,
                    content_type="text/html; charset=utf-8",
                    headers={
                        "Content-Security-Policy": acceptance.POLICY,
                        "Cache-Control": "no-store",
                    },
                )

        def dialog(d):
            errors.append("dialog")
            d.dismiss()

        ctx.route("**/*", request)
        page.on("pageerror", lambda _: errors.append("script"))
        page.on("dialog", dialog)
        page.on("download", lambda _: errors.append("download"))
        ctx.on("page", lambda _: errors.append("popup"))
        state = {"observed": {}, "checks": {}, "image": None}
        stage = "added"
        targets = steps(rows)
        try:
            page.goto(acceptance.ORIGIN, wait_until="load")
            for row in rows:
                flows.add(page, "bench", row)
            for stage, target in targets.items():
                if stage == "changed":
                    flows.select(page, "base", rows[1][0])
                if stage == "filtered":
                    flows.setcheck(page, "only", True)
                if stage == "restored":
                    flows.setcheck(page, "only", False)
                    page.reload(wait_until="load")
                if stage == "changed":
                    page.evaluate("document.fonts.ready.then(()=>true)")
                    if inspect is not None:
                        values = observe(page, rows)
                        columns = inspect(page)
                        if errors:
                            raise flows.Observation(errors[0])
                        return {"columns": columns, "values": values}
                    h = page.evaluate(
                        "Math.min(2700,Math.max(920,document.documentElement.scrollHeight))"
                    )
                    raw = page.screenshot(
                        animations="disabled",
                        clip={"x": 0, "y": 0, "width": 1360, "height": h},
                        full_page=True,
                    )
                    with image.open("xb") as f:
                        f.write(raw)
                    state["image"] = tasks.digest(raw)
                current = observe(page, rows[:4] if stage == "filtered" else rows)
                state["observed"][stage] = current
                state["checks"][stage] = compare(current, target)
                if errors:
                    raise flows.Observation(errors[0])
            state.update(failed_at=None, error=None)
        except flows.Observation as exc:
            state.update(failed_at=stage, error=str(exc))
        except TimeoutError:
            state.update(failed_at=stage, error="timeout")
        except Error:
            if page.is_closed() or not browser.is_connected():
                raise
            state.update(failed_at=stage, error="browser")
        return state
    finally:
        ctx.close()


def run(root, dest, arms):
    from playwright.sync_api import sync_playwright

    import acceptance

    rows = source_rows(root)
    dest.mkdir(exist_ok=True, parents=True)
    with sync_playwright() as w:
        for key in arms:
            home = root / key / "bench"
            path = home / ("r3" if (home / "r3").exists() else "r2")
            saved = dest / (key + ".json")
            audit.check(not saved.exists(), "Need a new destination")
            meta = audit.load(path / "browser/assessment.json")
            raw = tasks.extract((path / "response.txt").read_bytes().decode())
            record = {"input": rows, "arm": key, "document": meta["document"]}
            if raw:
                body = raw.encode()
                audit.check(
                    meta["document"] == tasks.digest(body)
                    and body == (path / "browser/product.html.txt").read_bytes(),
                    "Edited HTML",
                )
                browser = acceptance.chrome(w)
                try:
                    record["chrome"] = browser.version
                    record.update(probe(browser, body, rows, dest / (key + ".png")))
                finally:
                    browser.close()
            with saved.open("x") as f:
                json.dump(record, f, indent=2, ensure_ascii=False)
                f.write("\n")
            print(key, record.get("checks"), record.get("error"), flush=True)


def validate(root, files, arms):
    rows = source_rows(root)
    reference = steps(rows)
    for key in arms:
        d = audit.load(files / (key + ".json"))
        home = root / key / "bench"
        path = home / ("r3" if (home / "r3").exists() else "r2")
        meta = audit.load(path / "browser/assessment.json")
        audit.check(
            d["input"] == rows
            and d["document"] == meta["document"]
            and d["arm"] == key,
            "Changed application",
        )
        if not d["document"]:
            audit.check(set(d) == {"input", "arm", "document"}, "No application")
            continue
        audit.check(d["chrome"] == meta["chrome"], "Browser changed")
        if d["image"]:
            audit.check(
                audit.sha(files / (key + ".png")) == d["image"], "Screenshot changed"
            )
        actual = d["observed"]
        audit.check(
            list(actual) == list(reference)[: len(actual)]
            and list(actual) == list(d["checks"]),
            "Missing stage",
        )
        audit.check(
            d["error"] is not None
            or (d["failed_at"] is None and len(actual) == 4 and d["image"]),
            "Missing live record",
        )
        for stage, view in actual.items():
            audit.check(
                d["checks"][stage] == compare(view, reference[stage]),
                "Incorrect calculation",
            )
        print(key, len(actual), "stages checked", d["error"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=audit.FOLDER)
    p.add_argument("--run", action="store_true")
    p.add_argument("--output", type=Path)
    p.add_argument("--arms", nargs="+", choices=audit.ARMS, default=audit.ARMS)
    a = p.parse_args()
    if a.run and not a.output:
        p.error("Use an empty destination")
    dest = a.output or a.source / "measured"
    if a.run:
        run(a.source, dest, a.arms)
    validate(a.source, dest, a.arms)
