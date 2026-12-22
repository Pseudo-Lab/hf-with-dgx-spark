"""Real form interactions against the unchanged model file in a disposable origin."""

import argparse
import json
from collections import Counter
from pathlib import Path
from time import perf_counter_ns

from playwright.sync_api import Error, TimeoutError, sync_playwright

import flows
import rubric
import tasks

ORIGIN = "https://workbench.invalid/"
POLICY = (
    "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
    "img-src data:; font-src data:; object-src 'none'; frame-src 'none'; "
    "base-uri 'none'; connect-src 'none'; form-action 'none'; worker-src 'none'"
)


def chrome(p):
    return p.chromium.launch(
        executable_path=str(tasks.HERE / "browser.sh"),
        chromium_sandbox=True,
        headless=True,
        args=[
            "--disable-gpu",
            "--disable-dev-shm-usage",
            "--disable-sync",
            "--disable-background-networking",
            "--no-first-run",
            "--disable-default-apps",
            "--disable-component-update",
            "--no-pings",
            "--disable-extensions",
            "--disable-crash-reporter",
            "--disable-breakpad",
            "--no-default-browser-check",
            "--disable-features=Translate,MediaRouter",
        ],
    )


def inspect(browser, html, case, turn, folder):
    criteria = rubric.rubric(case, turn)
    passed = dict.fromkeys(criteria, False)
    failures = {}
    issues = Counter()
    views = {}
    if html is None:
        return passed, dict.fromkeys(criteria, "incomplete-document"), {}, {}
    for key in criteria:
        if key == "clean":
            continue
        viewport = (
            {"width": 390, "height": 844}
            if key == "mobile"
            else {"width": 1360, "height": 920}
        )
        context = browser.new_context(
            viewport=viewport,
            locale="ko-KR",
            timezone_id="Asia/Seoul",
            color_scheme="light",
            reduced_motion="reduce",
            service_workers="block",
            accept_downloads=False,
            permissions=[],
        )
        try:
            page = context.new_page()
            page.set_default_timeout(1400)
            page.set_default_navigation_timeout(7000)

            def note(msg):
                issues[msg] += 1

            def intercept(route, _request=None, main=page.main_frame):
                req = route.request
                if (
                    req.url == ORIGIN
                    and req.method == "GET"
                    and req.resource_type == "document"
                    and req.frame == main
                ):
                    route.fulfill(
                        status=200,
                        headers={
                            "Content-Type": "text/html; charset=utf-8",
                            "Content-Security-Policy": POLICY,
                            "Cache-Control": "no-store",
                            "X-Content-Type-Options": "nosniff",
                        },
                        body=html.encode(),
                    )
                else:
                    note("blocked-request")
                    route.abort()

            def close_dialog(dialog):
                note("dialog")
                dialog.dismiss()

            context.route("**/*", intercept)
            context.on("page", lambda _p: note("popup"))
            page.on("dialog", close_dialog)
            page.on("download", lambda _d: note("download"))
            page.on("pageerror", lambda _e: note("script-error"))
            page.on(
                "console",
                lambda m: (
                    note("csp")
                    if m.type == "error" and "Content Security Policy" in m.text
                    else None
                ),
            )
            page.goto(ORIGIN, wait_until="load")
            try:
                flows.check(page, case, turn, key)
                flows.need(page.url.split("#")[0] == ORIGIN, "navigation")
                passed[key] = True
            except flows.Observation as exc:
                failures[key] = str(exc)
            except TimeoutError:
                failures[key] = "control-timeout"
            except Error as exc:
                if (
                    page.is_closed()
                    or not browser.is_connected()
                    or "crash" in str(exc).lower()
                ):
                    raise
                failures[key] = "interaction-error"
            if key in ("desktop", "mobile"):
                page.evaluate("document.fonts.ready.then(()=>true)")
                geometry = page.evaluate("""() => {
                    const root=document.documentElement, inputs=Array.from(document.querySelectorAll("input,button,select"));
                    const controls=inputs.map(x=>x.getBoundingClientRect()).filter(r=>r.width && r.height);
                    return {width:innerWidth,height:innerHeight,scrollWidth:root.scrollWidth,scrollHeight:root.scrollHeight,
                        controls:controls.length,outside:controls.filter(r=>r.right > innerWidth+1||r.left < -1).length,
                        documentLanguage:document.documentElement.lang.startsWith("ko")};
                }""")
                if (
                    geometry["width"] != viewport["width"]
                    or geometry["height"] != viewport["height"]
                ):
                    raise RuntimeError("Viewport changed")
                # Bound the image even if a broken page creates an enormous document.
                png = page.screenshot(
                    animations="disabled",
                    clip={
                        "x": 0,
                        "y": 0,
                        "width": viewport["width"],
                        "height": min(
                            2700, max(viewport["height"], geometry["scrollHeight"])
                        ),
                    },
                    full_page=True,
                    timeout=7500,
                )
                (folder / (key + ".png")).write_bytes(png)
                views[key] = geometry | {"sha256": tasks.digest(png)}
            page.wait_for_timeout(65)
        finally:
            context.close()
    passed["clean"] = not issues
    if issues:
        failures["clean"] = "browser-errors"
    return passed, failures, dict(issues), views


def evaluate(browser, raw, folder, case, turn):
    if folder.exists():
        raise FileExistsError(folder)
    start = perf_counter_ns()
    folder.mkdir(parents=True)
    text = raw.decode()
    html = tasks.extract(text)
    if html is not None:
        (folder / "product.html.txt").write_bytes(html.encode())
    passed, failures, issues, views = inspect(browser, html, case, turn, folder)
    report = {
        "case": case,
        "turn": turn,
        "chrome": browser.version,
        "source": tasks.digest(raw),
        "document": tasks.digest(html.encode()) if html is not None else None,
        "strict_response": html is not None and text.strip() == html,
        "passed": passed,
        "failures": failures,
        "browser_issues": issues,
        "views": views,
        "feedback": rubric.feedback(case, turn, passed),
        "eval_ns": perf_counter_ns() - start,
    }
    (folder / "assessment.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case", choices=tasks.CASES)
    p.add_argument("turn", type=int, choices=(1, 2, 3))
    p.add_argument("response", type=Path)
    p.add_argument("destination", type=Path)
    a = p.parse_args()
    if a.response.stat().st_size > 700_000:
        p.error("Unreasonable response size")
    with sync_playwright() as w:
        b = chrome(w)
        try:
            report = evaluate(b, a.response.read_bytes(), a.destination, a.case, a.turn)
            print(
                a.case,
                a.turn,
                sum(report["passed"].values()),
                len(report["passed"]),
                sorted(report["failures"]),
            )
        finally:
            b.close()


if __name__ == "__main__":
    main()
