"""Black-box shipping checks. Reuse versioned handoff tests and isolated Chromium."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

from playwright.sync_api import sync_playwright

import accept_handoff
import acceptance
import continuity
import flows as f
import patch_plan as plan
import patch_work
import tasks


def exercise(browser, case, source, raw, folder):
    data = patch_work.dataset(source, case)
    result = {
        "case": case,
        "chrome": browser.version,
        "source": tasks.digest(raw),
        "rows": data,
        "views": {},
    }
    for form, size in patch_work.SCREENS.items():
        observed = {"viewport": list(size), "text": [], "image": None}

        def play(page, current, step, observed=observed, size=size, form=form):
            page.set_viewport_size(dict(zip(("width", "height"), size, strict=True)))
            rows = [r.copy() for r in data]
            for i, r in enumerate(rows):
                step(f"add-{i + 1}")
                if current == "stock":
                    f.add(page, case, r[:4], pack=r[4])
                else:
                    f.add(page, case, r)
            step("capture")
            page.evaluate("document.fonts.ready.then(()=>true)")
            image = page.screenshot(animations="disabled", timeout=6000)
            with (folder / (form + "-ticket.png")).open("xb") as file:
                file.write(image)
            observed["image"] = tasks.digest(image)
            f.expect_names(page, [r[0] for r in rows])
            observed["text"] = [f.find(page, r[0]).inner_text()[:650] for r in rows]
            f.need(
                page.evaluate("document.documentElement.scrollWidth<=innerWidth+1"),
                "horizontal",
            )
            step("check")
            continuity.inspect_rows(page, current, rows, rows[0])
            if current == "bench":
                for r, t in zip(rows, observed["text"], strict=True):
                    f.need(patch_work.displayed(t, r[2]), "seconds")
                f.select(page, "base", rows[1][0])
                continuity.inspect_rows(page, current, rows, rows[1])
                step("subsecond")
                tiny = ["짧은 작업", 3, "0.001", False]
                f.add(page, case, tiny)
                rows.append(tiny)
                continuity.inspect_rows(page, current, rows, rows[1])
                step("fractional-token")
                f.invalid(
                    page, case, ("조각 토큰", "6.9", "2", False), [r[0] for r in rows]
                )
                f.setcheck(page, "only", True)
                continuity.inspect_rows(page, current, rows[:-1], rows[1])
                f.setcheck(page, "only", False)
            else:
                step("receive")
                f.setcheck(page, "only", True)
                for i in (0, 3):
                    r = rows[i]
                    f.find(page, r[0]).locator("button.receive").click()
                    r[1] = 15 if i == 0 else 11
                    continuity.inspect_rows(
                        page, current, [z for z in rows if z[1] < z[2]]
                    )
                f.setcheck(page, "only", False)
                continuity.inspect_rows(page, current, rows)
            step("reopen")
            page.reload(wait_until="load")
            continuity.inspect_rows(page, current, rows, rows[1])
            if current == "stock":
                for i in (0, 3):
                    receive = f.find(page, rows[i][0]).locator("button.receive")
                    if (
                        receive.count()
                        and receive.is_visible()
                        and receive.is_enabled()
                    ):
                        receive.click()
                continuity.inspect_rows(page, current, rows)
            else:
                for r in rows[:-1]:
                    f.need(
                        patch_work.displayed(f.find(page, r[0]).inner_text(), r[2]),
                        "saved-precision",
                    )

        with patch.object(continuity, "working_day", play):
            observed["status"] = continuity.measure(browser, case, raw, raw, "day")
        result["views"][form] = observed
    print(
        "tickets",
        case,
        patch_work.check_record(result, case, source, folder),
        flush=True,
    )
    with (folder / "tickets.json").open("x") as output:
        json.dump(result, output, ensure_ascii=False, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("case", choices=plan.CASES)
    p.add_argument("document", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--tickets-only", action="store_true")
    a = p.parse_args()
    plan.check(0 < a.document.stat().st_size <= 700000, "Document size")
    raw = a.document.read_bytes()
    plan.check(tasks.extract(raw.decode()) == raw.decode(), "Document boundary")
    with sync_playwright() as pw:
        b = acceptance.chrome(pw)
        try:
            if a.tickets_only:
                a.folder.mkdir(parents=True, exist_ok=False)
            else:
                accept_handoff.score(b, a.source, a.case, raw, a.folder)
            exercise(b, a.case, a.source, raw, a.folder)
        finally:
            b.close()
