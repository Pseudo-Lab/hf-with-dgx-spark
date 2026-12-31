"""Test downloaded model files against an empty profile, then restart Chrome.

Each candidate has its own temporary profile. Only this new directory can
survive a restart. The product is read-only and the browser remains offline.
"""

import json
import re
import shlex
import tempfile
from pathlib import Path

from playwright.sync_api import Error, TimeoutError, sync_playwright

import direct
import flows as f
import measured
import reopen_check as check
import tasks


def launcher(tmp, profile, raw):
    shell = direct.launcher(tmp, raw)
    script = shell.read_text()
    needle = 'exec "${sandbox[@]}" '
    check.check(script.count(needle) == 1, "Missing isolated Chrome")
    value = shlex.quote(str(profile))
    # The private /tmp mounted by browser.sh disappears on each exit.
    shell.write_text(
        script.replace(needle, f"sandbox+=(--bind {value} {value})\n" + needle)
    )
    return shell


def start(pw, profile, script, wide):
    ctx = pw.chromium.launch_persistent_context(
        user_data_dir=profile,
        executable_path=script,
        chromium_sandbox=True,
        headless=True,
        args=[
            "--disable-gpu",
            "--disable-dev-shm-usage",
            "--disable-sync",
            "--disable-extensions",
            "--disable-background-networking",
            "--disable-component-update",
            "--no-first-run",
        ],
        viewport={"width": 1360, "height": 920}
        if wide
        else {"width": 390, "height": 844},
        locale="ko-KR",
        timezone_id="Asia/Seoul",
        color_scheme="light",
        reduced_motion="reduce",
        service_workers="block",
        accept_downloads=False,
        permissions=[],
    )
    return ctx


def inspect(page, case, rows):
    def number(locator):
        f.need(locator.count() == 1 and locator.is_visible(), "number-invisible")
        t = locator.inner_text().strip().replace("−", "-")
        f.need(
            re.fullmatch(r"[+-]?(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)", t),
            "number-format",
        )
        return int(t.replace(",", ""))

    if case == "bench":
        return measured.observe(page, rows)
    names = [r[0] for r in rows]
    f.expect_names(page, names)
    entries = []
    for r in rows:
        row = f.find(page, r[0])
        if case == "trip":
            f.need(str(r[2]) in row.inner_text().replace(",", ""), "amount")
        else:
            entries.append(
                [number(row.locator("." + k)) for k in ("now", "need", "cost")]
            )
    if case == "trip":
        return {
            "entries": names,
            "balance": [
                number(page.locator("#" + k)) for k in ("sum", "netA", "netB", "netC")
            ],
        }
    return {
        "entries": names,
        "rows": entries,
        "count": number(page.locator("#count")),
        "total": number(page.locator("#total")),
    }


def add(page, case, rows):
    for row in rows:
        if case == "trip":
            f.add(page, case, row[:3], people=row[3])
        elif case == "stock":
            f.add(page, case, row[:4], pack=row[4])
        else:
            f.add(page, case, row)
    if case == "bench":
        f.select(page, "base", rows[2][0])


def visit(ctx, part, case, rows, result):
    check.check(len(ctx.pages) == 1, "Need a single tab")
    page = ctx.pages[0]
    page.set_default_timeout(2000)
    page.set_default_navigation_timeout(7000)
    issues = []

    def route(req):
        r = req.request
        if (
            r.url == direct.FILE
            and r.method == "GET"
            and r.resource_type == "document"
            and r.frame == page.main_frame
        ):
            req.continue_()
        else:
            issues.append("external")
            req.abort()

    def dialog(d):
        issues.append("dialog")
        d.dismiss()

    def at(stage):
        result["stage"] = stage
        f.need(page.url.split("#")[0] == direct.FILE, "navigation")
        if issues:
            raise f.Observation(issues[0])

    ctx.route("**/*", route)
    page.on("pageerror", lambda _: issues.append("script-error"))
    page.on("download", lambda _: issues.append("download"))
    page.on("dialog", dialog)
    ctx.on("page", lambda _: issues.append("popup"))
    first, second = check.PHASES[part * 2 : part * 2 + 2]
    result["stage"] = first
    page.goto(direct.FILE, wait_until="load")
    at(first)
    if part == 0:
        f.expect_names(page, [])
        add(page, case, rows)
    result["views"][first] = inspect(page, case, check.data_after(case, rows, first))
    at(second)
    if part == 0:
        if case == "stock":
            for i in (2, 5):
                f.find(page, rows[i][0]).locator("button.receive").click()
        # This refresh catches lost state even before a full process restart.
        page.reload(wait_until="load")
    else:
        if case == "stock":
            for i in (2, 5):
                b = f.find(page, rows[i][0]).locator("button.receive")
                if b.count() and b.is_visible() and b.is_enabled():
                    b.click()
        f.erase(page, rows[1][0])
        page.reload(wait_until="load")
    result["views"][second] = inspect(page, case, check.data_after(case, rows, second))
    page.wait_for_timeout(70)
    at("close")


def one(pw, case, raw, rows):
    result = {"views": {}, "failure": None}
    with tempfile.TemporaryDirectory(dir="/tmp") as temp:
        folder = Path(temp)
        profile = folder / "profile"
        profile.mkdir(mode=0o700)
        script = launcher(folder, profile, raw)
        for n in (0, 1):
            with start(pw, profile, script, wide=n == 0) as ctx:
                version = ctx.browser.version
                check.check(
                    version == result.setdefault("chrome", version), "Changed browser"
                )
                result["processes"] = n + 1
                try:
                    visit(ctx, n, case, rows, result)
                except f.Observation as exc:
                    result["failure"] = str(exc)
                except TimeoutError:
                    result["failure"] = "control-timeout"
                except Error as exc:
                    if not ctx.browser.is_connected() or "crash" in str(exc).lower():
                        raise
                    result["failure"] = "interaction-error"
            if result["failure"] is not None:
                break
    return result


def run(root, output):
    data = check.cases(root / "products", root / "product-updates")
    with sync_playwright() as pw:
        for part, n in check.POINTS.items():
            records = {}
            result = {"inputs": data, "part": part, "points": n, "records": records}
            for key, case, path, sha in check.candidates(root, part):
                raw = (root / path).read_bytes()
                check.check(tasks.digest(raw) == sha, "Unbound document")
                row = one(pw, case, raw, data[case])
                issue = check.assess(case, data[case], row)
                records[key] = {"path": path, "sha256": sha, "issue": issue, "run": row}
                print(part, key, row["processes"], issue or "ok", flush=True)
            check.validate(root, part, result)
            with (output / (part + ".json")).open("x") as report:
                json.dump(result, report, indent=2, ensure_ascii=False, allow_nan=False)
                report.write("\n")
