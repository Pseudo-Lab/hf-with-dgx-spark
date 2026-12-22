"""Optional delivery check on the unmodified final files at file: URLs.

This does not influence the release score. Require bubblewrap as in the primary
test. Expose just one copy of one model document to a fresh isolated Chrome.
"""

import argparse
import json
import shlex
import tempfile
from pathlib import Path
from unittest.mock import patch

from playwright.sync_api import Error, TimeoutError, sync_playwright

import acceptance
import audit
import continuity
import flows
import tasks
from continuity import working_day

FILE = "file:///product/index.html"


def launcher(root, raw):
    html = root / "product.html"
    html.write_bytes(raw)
    wrapper = (tasks.HERE / "browser.sh").read_text()
    prefix = 'exec "${sandbox[@]}" '
    if wrapper.count(prefix) != 1:
        raise RuntimeError("Expected standard Chrome sandbox")
    cmd = (
        "sandbox+=(--dir /product --ro-bind "
        + shlex.quote(str(html))
        + " /product/index.html)\n"
    )
    start = root / "chrome"
    start.write_text(wrapper.replace(prefix, cmd + prefix))
    start.chmod(0o700)
    return start


def removal(page, case, step):
    step("mobile-fill")
    flows.seed(page, case)
    page.evaluate("document.fonts.ready.then(()=>true)")
    step("mobile-visible")
    buttons = page.locator("#rows button.remove")
    flows.need(buttons.count() == 3, "delete-buttons")
    facts = buttons.evaluate_all("""nodes => nodes.map(node => {
        const box=node.getBoundingClientRect()
        let left=0,right=innerWidth,scrollable=false
        for(let p=node.parentElement;p;p=p.parentElement){
            const x=getComputedStyle(p).overflowX
            if(x==='visible')continue
            const bounds=p.getBoundingClientRect()
            left=Math.max(left,bounds.left+p.clientLeft)
            right=Math.min(right,bounds.left+p.clientLeft+p.clientWidth)
            if((x==='scroll'||x==='auto')&&p.scrollWidth>p.clientWidth+1)scrollable=true
        }
        const range=document.createRange()
        range.selectNodeContents(node)
        const lines=new Set(Array.from(range.getClientRects(),r=>Math.round(r.top)))
        return {width:Math.round(box.width),height:Math.round(box.height),
          fullyVisible:box.width>0 && box.height>0 && box.left>=left-1 && box.right<=right+1,
          scrollable,lines:lines.size}
    })""")
    return facts


def examine(browser, case, scenario):
    issues = []
    facts = None
    ctx = browser.new_context(
        viewport={"width": 390, "height": 844}
        if scenario == "mobile"
        else {"width": 1360, "height": 920},
        locale="ko-KR",
        timezone_id="Asia/Seoul",
        color_scheme="light",
        reduced_motion="reduce",
        service_workers="block",
        accept_downloads=False,
        permissions=[],
    )
    where = "open"
    try:
        page = ctx.new_page()
        page.set_default_timeout(1800)
        page.set_default_navigation_timeout(7000)

        def boundary(route, _request=None):
            req = route.request
            if (
                req.url == FILE
                and req.method == "GET"
                and req.resource_type == "document"
                and req.frame == page.main_frame
            ):
                route.continue_()
            else:
                issues.append("external")
                route.abort()

        def dialog(d):
            issues.append("dialog")
            d.dismiss()

        def step(s):
            nonlocal where
            flows.need(page.url.split("#")[0] == FILE, "navigation")
            if issues:
                raise flows.Observation(issues[0])
            where = s

        ctx.route("**/*", boundary)
        page.on("pageerror", lambda _: issues.append("script-error"))
        page.on("download", lambda _: issues.append("download"))
        page.on("dialog", dialog)
        ctx.on("page", lambda _: issues.append("popup"))
        page.goto(FILE, wait_until="load")
        try:
            if scenario == "persist":
                step("persist")
                flows.check(page, case, 2, "persist")
            elif scenario == "day":
                working_day(page, case, step)
            elif scenario == "mobile":
                facts = removal(page, case, step)
                step("mobile-remove")
                names = [r[0] for r in flows.SAMPLES[case]]
                flows.erase(page, names[1])
                page.reload(wait_until="load")
                flows.expect_names(page, names[::2])
                flows.sums(page, case, flows.SAMPLES[case][::2])
            else:
                raise ValueError(scenario)
            page.wait_for_timeout(65)
            step("complete")
            failure = None
        except flows.Observation as ex:
            failure = str(ex)
        except TimeoutError:
            failure = "control-timeout"
        except Error as ex:
            if (
                page.is_closed()
                or not browser.is_connected()
                or "crash" in str(ex).lower()
            ):
                raise
            failure = "interaction-error"
        result = {"stage": where, "failure": failure}
        if scenario == "mobile":
            result["buttons"] = facts
        return result
    finally:
        ctx.close()


def one(w, raw, case):
    with tempfile.TemporaryDirectory() as tmp:
        script = launcher(Path(tmp), raw)
        b = w.chromium.launch(
            executable_path=str(script),
            chromium_sandbox=True,
            headless=True,
            args=[
                "--disable-gpu",
                "--disable-dev-shm-usage",
                "--no-first-run",
                "--disable-sync",
                "--disable-extensions",
                "--disable-background-networking",
                "--disable-component-update",
            ],
        )
        try:
            return {
                "chrome": b.version,
                **{k: examine(b, case, k) for k in ("persist", "day", "mobile")},
            }
        finally:
            b.close()


def visible_names(page, case, step, use_final):
    """Diagnose existing records even if v1 has a bad total or a nested table."""
    originals = flows.SAMPLES[case]

    def present():
        contents = page.locator("#rows").inner_text()
        flows.need(all(r[0] in contents for r in originals), "missing-name")

    step("initial")
    for item in originals:
        flows.add(page, case, item)
    present()
    step("reload")
    page.reload(wait_until="load")
    present()
    step("upgrade")
    use_final()
    page.reload(wait_until="load")
    present()


def name_check(w, home, case, last):
    first_file = home / "r1" / "response.txt"
    original = tasks.extract(first_file.read_bytes().decode())
    first = original.encode() if original is not None else None
    audit.check(
        first is None
        or (
            len(first) < 700000
            and (home / "r1/browser/product.html.txt").read_bytes() == first
        ),
        "Edited first release",
    )
    browser = acceptance.chrome(w)
    try:
        # Keep the isolated host, intercepts and load checks identical to the
        # original evaluation. The additional observation changes no page code.
        with patch.object(continuity, "upgrade", visible_names):
            return continuity.measure(browser, case, first, last, "upgrade")
    finally:
        browser.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--arms", nargs="+", choices=audit.ARMS, default=audit.ARMS)
    args = p.parse_args()
    if args.output.exists():
        p.error("Choose a new file")
    result = []
    with sync_playwright() as w:
        for arm in args.arms:
            for case in tasks.CASES:
                home = args.folder / arm / case
                n = 3 if (home / "r3").is_dir() else 2
                path = home / f"r{n}"
                record = audit.load(path / "browser/assessment.json")
                row = {
                    "arm": arm,
                    "case": case,
                    "turn": n,
                    "document": record["document"],
                }
                body = tasks.extract((path / "response.txt").read_bytes().decode())
                if body is not None:
                    raw = (path / "browser/product.html.txt").read_bytes()
                    audit.check(
                        len(raw) < 700000
                        and body.encode() == raw
                        and tasks.digest(raw) == record["document"],
                        "Edited product",
                    )
                    row.update(one(w, raw, case))
                    row["names"] = name_check(w, home, case, raw)
                else:
                    audit.check(record["document"] is None, "Missing document")
                print(
                    arm,
                    case,
                    {
                        k: v
                        for k, v in row.items()
                        if k in ("persist", "day", "mobile", "names")
                    },
                    flush=True,
                )
                result.append(row)
    with args.output.open("x") as out:
        json.dump(result, out, ensure_ascii=False, indent=2)
        out.write("\n")


if __name__ == "__main__":
    main()
