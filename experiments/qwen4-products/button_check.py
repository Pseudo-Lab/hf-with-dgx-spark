"""Post-hoc diagnostic for missing button selectors. Never changes the score."""

import argparse
import json
import re
from pathlib import Path
from unittest.mock import patch

import rubric
import tasks

ROOT = tasks.HERE.parents[1] / "reports/qwen4-gb10/gb10-01/products"
KEYS = ("add", "delete", "persist", "fallback")


def selected(folder):
    for arm in (*tasks.ARMS, "hibana"):
        root = folder / arm
        log = json.loads((root / "run.json").read_bytes())
        if not log["finished"]:
            raise ValueError("Finish all model calls first")
        for step in log["attempts"]:
            case, n = step["case"], step["turn"]
            site = root / case / f"r{n}" / "browser"
            raw = (site / "assessment.json").read_bytes()
            assessment = json.loads(raw)
            if tasks.digest(raw) != step["assessment"]:
                raise ValueError("Different acceptance record")
            choices = [
                k for k in KEYS if assessment["failures"].get(k) == "control-timeout"
            ]
            if not choices:
                continue
            doc = (site / "product.html.txt").read_bytes()
            if tasks.digest(doc) != assessment["document"]:
                raise ValueError("Different model document")
            yield (
                {
                    "arm": arm,
                    "case": case,
                    "turn": n,
                    "document": assessment["document"],
                    "checks": choices,
                    "chrome": assessment["chrome"],
                },
                doc,
            )


class Labels:
    """Forward every normal test. For a missing #add, locate the visible 추가 button."""

    def __init__(self, page, counts):
        self.page = page
        self.counts = counts

    def __getattr__(self, key):
        return getattr(self.page, key)

    def locator(self, query, *args, **kw):
        if (
            query not in ("button#add", "button#add:focus")
            or self.page.locator("button#add").count()
        ):
            return self.page.locator(query, *args, **kw)
        button = self.page.get_by_role("button", name="추가", exact=True)
        self.counts["add"] += 1
        if query.endswith(":focus"):
            button = button.and_(self.page.locator(":focus"))
        return button


def location(base, item):
    return base / "buttons" / item["arm"] / item["case"] / f"r{item['turn']}"


def inspect(browser, item, doc, base):
    import acceptance
    import flows

    if browser.version != item["chrome"]:
        raise ValueError("Different Chrome version")
    original = flows.check
    counts = {"add": 0, "delete": 0}
    folder = location(base, item)
    folder.mkdir(exist_ok=False, parents=True)

    def renamed(page, case, turn, key):
        return original(Labels(page, counts), case, turn, key)

    def erase(page, name):
        row = flows.find(page, name)
        button = row.locator("button.remove")
        if not button.count():
            counts["delete"] += 1
            button = row.get_by_role("button", name=re.compile(r"(?:^|\s)삭제$"))
            flows.need(
                button.count() == 1 and button.inner_text().strip() == "삭제",
                "button-text",
            )
        button.click()

    with patch.object(flows, "check", renamed), patch.object(flows, "erase", erase):
        passed, failures, issues, views = acceptance.inspect(
            browser, doc.decode(), item["case"], item["turn"], folder
        )
    return {
        "source": item,
        "passed": passed,
        "failures": failures,
        "issues": issues,
        "lookups": counts,
        "views": views,
    }


def validate(folder, output):
    results = json.loads(output.read_bytes())
    for (item, _), r in zip(selected(folder), results, strict=True):
        verdict = r["passed"]
        counts = r["lookups"]
        if not (
            r["source"] == item
            and set(verdict) == set(rubric.rubric(item["case"], item["turn"]))
            and all(type(x) is bool for x in verdict.values())
            and {k for k, v in verdict.items() if not v} == set(r["failures"])
            and verdict["clean"] == (not r["issues"])
            and set(counts) == {"add", "delete"}
            and all(type(x) is int and x >= 0 for x in counts.values())
            and all(
                tasks.digest(
                    (location(output.parent, item) / (v + ".png")).read_bytes()
                )
                == r["views"][v]["sha256"]
                for v in ("desktop", "mobile")
            )
        ):
            raise ValueError("Untracked diagnostic")
    print(len(results), "documents with button timeouts")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=ROOT)
    p.add_argument("--output", type=Path)
    p.add_argument("--run", action="store_true")
    a = p.parse_args()
    output = a.output or a.source / "button-check.json"
    if a.run:
        from playwright.sync_api import sync_playwright

        import acceptance

        with sync_playwright() as proc:
            browser = acceptance.chrome(proc)
            try:
                results = [
                    inspect(browser, i, d, output.parent) for i, d in selected(a.source)
                ]
            finally:
                browser.close()
        with output.open("x") as file:
            json.dump(results, file, indent=2)
            file.write("\n")
    validate(a.source, output)


if __name__ == "__main__":
    main()
