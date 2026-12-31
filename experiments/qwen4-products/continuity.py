"""Held-out checks. Never send observations to a model or change the primary score."""

import argparse
import json
from pathlib import Path

from playwright.sync_api import Error, TimeoutError, sync_playwright

import acceptance as site
import flows as f
import tasks

ARMS = tasks.ARMS + ("hibana",)
# New requests, in chronological order. Names are disjoint for text lookup.
WORK = {
    "bench": [
        ("긴 문맥", 1212, "49.25", True),
        ("영문 코드", 6077, "83.125", False),
        ("시제품 17", 809, "11.4", False),
        ("텍스트 & 표", 4138, "51.75", True),
        ("루프 해제", 1097, "28.5", True),
        ("야간 실행", 2129, "43.75", True),
    ],
    "trip": [
        ("아침 버스", "C", 8351, "AB"),
        ("종일권", "B", 120010, "ABC"),
        ("수영장", "A", 9799, "AC"),
        ("점심 & 음료", "A", 9251, "C"),
        ("전망대", "B", 4157, "BC"),
        ("막차", "B", 7901, "AC"),
    ],
    "stock": [
        ("북마크", 7, 9, 1042, 7),
        ("유성펜", 18, 18, 1700, 3),
        ("색지", 5, 3, 640, 2),
        ("카드 & 봉투", 0, 13, 2212, 5),
        ("연필깎이", 17, 35, 3850, 6),
        ("필통", 0, 57, 8521, 10),
    ],
}


def inspect_rows(p, case, data, base=None):
    f.expect_names(p, [v[0] for v in data])
    if case == "trip":
        f.balances(p, data)
    elif case == "bench":
        f.sums(p, case, data)
        f.need(p.locator("#base").input_value() == base[0], "base")
        for name, tokens, seconds, _ in data:
            ratio = (tokens / float(seconds)) / (base[1] / float(base[2]))
            f.num(f.find(p, name).locator(".ratio"), f"{ratio:.2f}", places=True)
    elif case == "stock":
        total = 0
        for name, now, target, price, pack in data:
            n = ((max(target - now, 0) + pack - 1) // pack) * pack
            row = f.find(p, name)
            f.num(row.locator(".now"), now)
            f.num(row.locator(".need"), n)
            f.num(row.locator(".cost"), price * n)
            total += n * price
        f.num(p.locator("#count"), len(data))
        f.num(p.locator("#total"), total)
    else:
        raise ValueError(case)


def working_day(p, case, step):
    data = WORK[case].copy()
    for i, item in enumerate(data):
        step("add-" + str(i + 1))
        if case == "trip":
            f.add(p, case, item[:3], people=item[3])
        elif case == "stock":
            f.add(p, case, item[:4], pack=item[4])
        else:
            f.add(p, case, item)
    step("six")
    inspect_rows(p, case, data, data[0])
    step("change")
    if case == "bench":
        f.select(p, "base", data[2][0])
        f.setcheck(p, "only", True)
        inspect_rows(p, case, [v for v in data if v[-1]], data[2])
        f.setcheck(p, "only", False)
    elif case == "stock":
        f.setcheck(p, "only", True)
        f.find(p, data[3][0]).locator("button.receive").click()
        # Zero on hand, 13 requested in packs of 5 means 15 on hand now.
        data[3] = (data[3][0], 15, *data[3][2:])
        inspect_rows(p, case, [v for v in data if v[1] < v[2]])
        f.setcheck(p, "only", False)
    step("remove")
    f.erase(p, data[1][0])
    del data[1]
    inspect_rows(p, case, data, data[1])
    step("reopen")
    p.reload(wait_until="load")
    inspect_rows(p, case, data, data[1])


def upgrade(p, case, step, use_final):
    data = f.SAMPLES[case]
    names = [item[0] for item in data]
    step("initial")
    f.seed(p, case)
    f.sums(p, case, data)
    step("reload")
    p.reload(wait_until="load")
    f.expect_names(p, names)
    f.sums(p, case, data)
    step("upgrade")
    use_final()
    p.reload(wait_until="load")
    f.expect_names(p, names)
    f.sums(p, case, data)


def measure(browser, case, first, last, kind):
    if kind not in ("upgrade", "day"):
        raise ValueError(kind)
    body = first if kind == "upgrade" else last
    where = "initial" if kind == "upgrade" else "open"
    if not body:
        return {"stage": where, "failure": "incomplete-document"}
    context = browser.new_context(
        viewport={"width": 1360, "height": 920},
        locale="ko-KR",
        timezone_id="Asia/Seoul",
        color_scheme="light",
        reduced_motion="reduce",
        service_workers="block",
        accept_downloads=False,
        permissions=[],
    )
    try:
        p = context.new_page()
        p.set_default_timeout(1600)
        p.set_default_navigation_timeout(7000)
        issues = []
        served = []

        def intercept(route, _request=None):
            req = route.request
            if (
                req.url == site.ORIGIN
                and req.method == "GET"
                and req.resource_type == "document"
                and req.frame == p.main_frame
            ):
                served.append(tasks.digest(body))
                route.fulfill(
                    status=200,
                    body=body,
                    headers={
                        "Content-Type": "text/html; charset=utf-8",
                        "Content-Security-Policy": site.POLICY,
                        "Cache-Control": "no-store",
                        "X-Content-Type-Options": "nosniff",
                    },
                )
            else:
                issues.append("blocked-request")
                route.abort()

        def on_dialog(dialog):
            issues.append("dialog")
            dialog.dismiss()

        def step(label):
            nonlocal where
            f.need(p.url.split("#")[0] == site.ORIGIN, "navigation")
            if issues:
                raise f.Observation(issues[0])
            where = label

        def use_final():
            nonlocal body
            f.need(bool(last), "incomplete-document")
            body = last

        context.route("**/*", intercept)
        context.on("page", lambda _: issues.append("popup"))
        p.on("download", lambda _: issues.append("download"))
        p.on("dialog", on_dialog)
        p.on("pageerror", lambda _: issues.append("script-error"))
        try:
            p.goto(site.ORIGIN, wait_until="load")
            if kind == "upgrade":
                upgrade(p, case, step, use_final)
                sequence = [first, first, last]
            else:
                working_day(p, case, step)
                sequence = [last, last]
            p.wait_for_timeout(65)
            f.need(
                served == [tasks.digest(doc) for doc in sequence], "unexpected-reload"
            )
            step("complete")
            reason = None
        except f.Observation as e:
            reason = str(e)
        except TimeoutError:
            reason = "control-timeout"
        except Error as e:
            if p.is_closed() or not browser.is_connected() or "crash" in str(e).lower():
                raise
            reason = "interaction-error"
        return {"stage": where, "failure": reason}
    finally:
        context.close()


def assess(browser, root, arm, case):
    path = root / arm / case

    def doc(n):
        response = (path / f"r{n}" / "response.txt").read_bytes()
        if len(response) > 700000:
            raise ValueError("Unexpected file size")
        s = tasks.extract(response.decode())
        if s is not None:
            raw = (path / f"r{n}" / "browser/product.html.txt").read_bytes()
            if raw != s.encode():
                raise ValueError("Edited product")
            return raw
        return None

    final = 3 if (path / "r3").is_dir() else 2
    first = doc(1)
    last = doc(final)
    return {
        "arm": arm,
        "case": case,
        "turn": final,
        "first": tasks.digest(first) if first else None,
        "last": tasks.digest(last) if last else None,
        **{k: measure(browser, case, first, last, k) for k in ("upgrade", "day")},
    }


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("root", type=Path)
    a.add_argument("output", type=Path)
    a.add_argument("--arms", choices=ARMS, nargs="+", default=ARMS)
    options = a.parse_args()
    if options.output.exists() or len(set(options.arms)) != len(options.arms):
        a.error("Use a new output path and unique arms")
    with sync_playwright() as w:
        b = site.chrome(w)
        try:
            report = {"chrome": b.version, "entries": []}
            for arm in options.arms:
                for case in tasks.CASES:
                    d = assess(b, options.root, arm, case)
                    print(arm, case, d["upgrade"], d["day"], flush=True)
                    report["entries"].append(d)
        finally:
            b.close()
    with options.output.open("x") as out:
        json.dump(report, out, ensure_ascii=False, indent=2)
        out.write("\n")


if __name__ == "__main__":
    main()
