"""Repeat the file persistence probe in 14 contexts of the same browser.

The original diagnostic output is a troubleshooting trace, separate from
the fresh-browser series. Subsequent runs may not reproduce any failure.
"""

import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

from playwright.sync_api import sync_playwright

import direct
import flows

base = Path(sys.argv[1])
file = base / "channel4/trip/r3/browser/product.html.txt"
if (
    direct.tasks.digest(file.read_bytes())
    != "0f9e3fcc50aae4b83799caf194134ea253744c71950c869c49f6aad149938ee4"
):
    raise ValueError("Need original product")
with sync_playwright() as w, tempfile.TemporaryDirectory() as d:
    start = direct.launcher(Path(d), file.read_bytes())
    browser = w.chromium.launch(
        executable_path=str(start),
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
    original = flows.expect_names
    for i in range(14):
        moments = []

        def inspect(p):
            return p.evaluate("""()=>({doc:document.readyState,n:document.getElementById('rows')?.children.length,
                texts:Array.from(document.querySelectorAll('#rows > *')).map(r=>r.firstElementChild?.textContent),
                names:(JSON.parse(localStorage.getItem('split_expense_v2')||'[]')).map(r=>r.name)})""")

        def observe(page, names, moments=moments):
            try:
                original(page, names)
            except flows.Observation:
                before = inspect(page)
                page.wait_for_timeout(180)
                moments.append([names, before, inspect(page)])
                raise
            moments.append(names)

        with patch.object(flows, "expect_names", observe):
            o = direct.examine(browser, "trip", "persist")
        print(
            i,
            o["failure"],
            len(moments),
            moments[-1] if o["failure"] else "",
            flush=True,
        )
    browser.close()
