"""Enter two measured native durations before and after each handoff.

All precisions are derived from the same nanoseconds. This diagnostic never
contributes to the score or to model timings.
"""

import argparse
import json
import re
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

import audit
import measured
import tasks

ARMS = (*tasks.ARMS, "hibana")
DIGITS = (0, 1, 2, 3, 9)
LABELS = ("before", "after")


def variants(source):
    raw = measured.source_rows(source)[:2]
    return {
        places: [
            [name, n, format(Decimal(t), f".{places}f"), bit] for name, n, t, bit in raw
        ]
        for places in DIGITS
    }


def docs(source, updates):
    for arm in ARMS:
        attempts = audit.load(source / arm / "run.json")["attempts"]
        last = max(z["turn"] for z in attempts if z["case"] == "bench")
        for key, p in zip(
            LABELS,
            (source / arm / "bench" / f"r{last}", updates / arm / "bench"),
            strict=True,
        ):
            record = audit.load(p / "browser/assessment.json")
            text = (p / "response.txt").read_bytes()
            html = tasks.extract(text.decode())
            audit.check(
                record["source"] == tasks.digest(text) and record["case"] == "bench",
                "Unexpected response",
            )
            doc = None
            if html is not None:
                doc = (p / "browser/product.html.txt").read_bytes()
                audit.check(
                    doc == html.encode() and record["document"] == tasks.digest(doc),
                    "Changed HTML",
                )
            else:
                audit.check(record["document"] is None, "Missing document")
            yield arm, key, record, doc


def capture(page):
    items = page.locator("#rows > *:visible").all_inner_texts()
    error = page.locator("#error")
    return {
        "rows": [x[:320] for x in items[:3]],
        "count": len(items),
        "notice": error.inner_text().strip()[:200]
        if error.count() == 1 and error.is_visible()
        else "",
    }


def verify_view(view, rows):
    result = {"two_rows": False, "both_times": False, "both_rates": False}
    if not view or view["count"] != 2 or len(view["rows"]) != 2:
        return result
    accepted = times = rates = 0
    for label, n, seconds, _ in rows:
        found = [t for t in view["rows"] if label in t]
        if len(found) != 1:
            continue
        accepted += 1
        tokens = re.findall(
            r"(?<![.0-9])(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?(?![.0-9])",
            found[0],
        )
        values = [v.replace(",", "") for v in tokens[:24] if len(v) < 40]
        times += any(Decimal(v) == Decimal(seconds) for v in values)
        rate = format(Decimal(n) / Decimal(seconds), ".2f")
        rates += rate in values
    return {
        "two_rows": accepted == 2,
        "both_times": times == 2,
        "both_rates": rates == 2,
    }


def trial(browser, body, rows, path):
    import continuity
    import flows

    obs = {"entered": None, "reloaded": None, "image": None}

    def exercise(page, case, step):
        for i, row in enumerate(rows):
            step(f"add-{i + 1}")
            flows.add(page, case, row)
        step("entered")
        obs["entered"] = capture(page)
        if path:
            page.evaluate("document.fonts.ready.then(()=>true)")
            raw = page.screenshot(animations="disabled", timeout=6000)
            with path.open("xb") as f:
                f.write(raw)
            obs["image"] = tasks.digest(raw)
        step("reload")
        page.reload(wait_until="load")
        obs["reloaded"] = capture(page)

    with patch.object(continuity, "working_day", exercise):
        status = continuity.measure(browser, "bench", body, body, "day")
    return {
        **obs,
        **status,
        **{k + "_check": verify_view(obs[k], rows) for k in ("entered", "reloaded")},
    }


def record(source, updates, folder):
    from playwright.sync_api import sync_playwright

    import acceptance

    values = variants(source)
    folder.mkdir(parents=True, exist_ok=False)
    records = []
    with sync_playwright() as p:
        browser = acceptance.chrome(p)
        try:
            for arm, key, site, body in docs(source, updates):
                audit.check(browser.version == site["chrome"], "Unexpected browser")
                for digits, rows in values.items():
                    image = folder / f"{arm}-{key}.png" if digits == 9 else None
                    row = trial(browser, body, rows, image)
                    records.append(
                        {
                            "arm": arm,
                            "stage": key,
                            "document": site["document"],
                            "digits": digits,
                            "inputs": rows,
                            "result": row,
                        }
                    )
                print(arm, key, records[-1]["result"]["entered_check"], flush=True)
        finally:
            browser.close()
    with (folder / "measurements.json").open("x") as file:
        json.dump(records, file, indent=2, ensure_ascii=False)
        file.write("\n")


def validate(source, updates, folder):
    values = variants(source)
    data = iter(audit.load(folder / "measurements.json"))
    for arm, key, site, _ in docs(source, updates):
        for digits, rows in values.items():
            r = next(data)
            audit.check(
                (r["arm"], r["stage"], r["digits"], r["inputs"], r["document"])
                == (arm, key, digits, rows, site["document"]),
                "Altered precision experiment",
            )
            d = r["result"]
            ok = d["stage"] == "complete"
            audit.check(ok == (d["failure"] is None), "Missing failure")
            for phase in ("entered", "reloaded"):
                audit.check(
                    (not ok or d[phase] is not None)
                    and verify_view(d[phase], rows) == d[phase + "_check"],
                    "Different visible numbers",
                )
            if d["image"] is not None:
                audit.check(
                    digits == 9
                    and audit.sha(folder / f"{arm}-{key}.png") == d["image"],
                    "Different precision screenshot",
                )
            else:
                audit.check(not ok or digits != 9, "Missing screenshot")
    audit.check(next(data, None) is None, "Unexpected extra precision observation")
    print("Verified both native timers at five precisions in twelve versions")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=audit.FOLDER)
    p.add_argument(
        "--updates", type=Path, default=audit.FOLDER.parent / "product-updates"
    )
    p.add_argument("--folder", type=Path)
    p.add_argument("--run", action="store_true")
    a = p.parse_args()
    folder = a.folder or a.updates / "precision"
    if a.run:
        record(a.source, a.updates, folder)
    validate(a.source, a.updates, folder)


if __name__ == "__main__":
    main()
