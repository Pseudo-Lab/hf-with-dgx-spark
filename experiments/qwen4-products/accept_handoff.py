"""Score the handed-off release once, with the original browser restrictions."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

from playwright.sync_api import sync_playwright

import acceptance
import continuity
import flows as f
import handoff
import tasks


def upgrade(page, case, step, use_final):
    # The old application can contain wrong rounding or multiple entries in a
    # nested table. Require its three saved names, then verify the new totals.
    data = f.SAMPLES[case]
    names = [v[0] for v in data]

    def present():
        visible = page.locator("#rows").inner_text()
        f.need(all(name in visible for name in names), "old-entry")

    step("initial")
    for entry in data:
        f.add(page, case, entry)
    present()
    step("reload")
    page.reload(wait_until="load")
    present()
    step("upgrade")
    use_final()
    page.reload(wait_until="load")
    f.expect_names(page, names)
    f.sums(page, case, data)
    step("follow-up")
    f.erase(page, names[1])
    f.expect_names(page, names[::2])
    f.sums(page, case, data[::2])


def mobile(page, case, step):
    page.set_viewport_size({"width": 390, "height": 844})
    data = f.SAMPLES[case]
    step("seed")
    f.seed(page, case)
    page.evaluate("document.fonts.ready.then(()=>true)")
    step("visible")
    for name, *_ in data:
        button = f.find(page, name).locator("button.remove")
        f.need(button.is_visible() and button.is_enabled(), "remove-disabled")
        visible = button.evaluate("""x=>{
            const box=x.getBoundingClientRect()
            let left=0,right=innerWidth
            for(let p=x.parentElement;p;p=p.parentElement){
                if(getComputedStyle(p).overflowX==='visible')continue
                const bounds=p.getBoundingClientRect()
                left=Math.max(left,bounds.left+p.clientLeft)
                right=Math.min(right,bounds.left+p.clientLeft+p.clientWidth)
            }
            return box.left>=left-1 && box.right<=right+1
        }""")
        f.need(visible, "horizontal-swipe")
    step("mobile-delete")
    f.erase(page, data[1][0])
    page.reload(wait_until="load")
    f.expect_names(page, [r[0] for r in data[::2]])
    f.sums(page, case, data[::2])


def score(browser, root, case, raw, path):
    result = acceptance.evaluate(browser, raw, path, case, 3)
    first = handoff.original(root, case)[0].encode()
    body = tasks.extract(raw.decode())
    last = body.encode() if body else None
    day = continuity.measure(browser, case, first, last, "day")
    # Reuse the isolated origin, routing and version transition checks.
    with (
        patch.object(continuity, "upgrade", upgrade),
        patch.object(continuity, "working_day", mobile),
    ):
        retained = continuity.measure(browser, case, first, last, "upgrade")
        visible = continuity.measure(browser, case, first, last, "day")
    side = {
        "case": case,
        "chrome": browser.version,
        "source": tasks.digest(raw),
        "first": tasks.digest(first),
        "day": day,
        "migration": retained,
        "mobile": visible,
    }
    with (path / "extra.json").open("x") as dest:
        json.dump(side, dest, ensure_ascii=False, indent=2)
        dest.write("\n")
    print(
        case,
        sum(result["passed"].values()),
        "of 17",
        result["failures"],
        *[side[k]["failure"] for k in ("day", "migration", "mobile")],
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("case", choices=tasks.CASES)
    p.add_argument("response", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    if a.response.stat().st_size > 700000:
        p.error("Unexpected reply size")
    with sync_playwright() as w:
        b = acceptance.chrome(w)
        try:
            score(b, a.root, a.case, a.response.read_bytes(), a.output)
        finally:
            b.close()
