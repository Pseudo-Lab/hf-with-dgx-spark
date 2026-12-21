"""Trace the first fresh local reload failure without editing the application."""

import argparse
import json
import tempfile
from pathlib import Path

from playwright.sync_api import sync_playwright

import acceptance
import direct
import flows
import tasks

PIN = "0f9e3fcc50aae4b83799caf194134ea253744c71950c869c49f6aad149938ee4"
N = 8


def observe(page, names):
    text = flows.rows(page).all_inner_texts()
    stored = page.evaluate("""()=> {
      try {
        const data=JSON.parse(localStorage.getItem("split_expense_v2")||"[]")
        return data.map(x=>x.name)
      } catch(e) {return null}
    }""")
    return {
        "rows": len(text),
        "match": len(text) == len(names)
        and all(any(name in t for t in text) for name in names),
        "stored": len(stored) if stored is not None else None,
        "stored_match": stored == names,
    }


def trial(w, path, raw, mode, bare):
    # New browser, new context, same mounted bytes and flags in every trial.
    b = w.chromium.launch(
        executable_path=str(path),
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
    url = acceptance.ORIGIN if mode == "web" else direct.FILE
    ctx = b.new_context(
        viewport={"width": 1360, "height": 920},
        locale="ko-KR",
        timezone_id="Asia/Seoul",
        color_scheme="light",
        reduced_motion="reduce",
        service_workers="block",
        accept_downloads=False,
        permissions=[],
    )
    errors = []
    try:
        page = ctx.new_page()
        page.set_default_timeout(2500)

        def intercept(route, _request=None):
            r = route.request
            if (
                r.method != "GET"
                or r.url != url
                or r.frame != page.main_frame
                or r.resource_type != "document"
            ):
                errors.append("blocked")
                route.abort()
            elif mode == "web":
                route.fulfill(
                    body=raw,
                    content_type="text/html; charset=utf-8",
                    headers={
                        "Cache-Control": "no-store",
                        "Content-Security-Policy": acceptance.POLICY,
                    },
                )
            else:
                route.continue_()

        ctx.route("**/*", intercept)
        page.on("pageerror", lambda _: errors.append("error"))
        page.goto(url, wait_until="load")
        names = [r[0] for r in flows.SAMPLES["trip"]]
        flows.seed(page, "trip")
        before = None if bare else observe(page, names)
        if mode == "pause":
            page.wait_for_timeout(1000)
        page.reload(wait_until="load")
        after = observe(page, names)
        return {
            "mode": mode,
            "chrome": b.version,
            "before": before,
            "after": after,
            "issues": errors,
        }
    finally:
        ctx.close()
        b.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--skip-before", action="store_true")
    a = p.parse_args()
    raw = (a.root / "channel4/trip/r3/browser/product.html.txt").read_bytes()
    if a.dest.exists() or tasks.digest(raw) != PIN:
        p.error("Need the original observed file and a new destination")
    trials = []
    with sync_playwright() as w, tempfile.TemporaryDirectory() as d:
        path = direct.launcher(Path(d), raw)
        modes = ("file", "web", "pause")
        for n in range(N):
            i = n % 3
            for mode in modes[i:] + modes[:i]:
                r = trial(w, path, raw, mode, a.skip_before)
                trials.append({"round": n, **r})
                print(
                    n,
                    mode,
                    (r["before"] or {}).get("rows"),
                    (r["before"] or {}).get("stored"),
                    r["after"]["rows"],
                    r["after"]["stored"],
                    flush=True,
                )
    with a.dest.open("x") as f:
        json.dump({"document": PIN, "trials": trials}, f, ensure_ascii=False, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
