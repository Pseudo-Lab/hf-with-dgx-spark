"""Visual diagnostics on the same measured inputs. Separate from acceptance."""

import argparse
import json
import math
from itertools import chain
from pathlib import Path

import audit
import measured
import tasks


def compare(sample):
    """Count columns sharing both edges within 1 CSS pixel across all six rows."""
    heads, rows = sample["headers"], sample["rows"]
    if (
        not heads
        or len(rows) != 6
        or len(sample["labels"]) != len(heads)
        or any(len(r) != len(heads) for r in rows)
    ):
        return None
    for a, b in chain(heads, *rows):
        audit.check(
            all(type(v) in (int, float) and math.isfinite(v) for v in (a, b))
            and b >= a,
            "Invalid rectangle",
        )
    matching = 0
    separate = []
    for j, (a, b) in enumerate(heads):
        if a == b or any(r[j][0] == r[j][1] for r in rows):
            return None
        if all(abs(r[j][0] - a) <= 1 and abs(r[j][1] - b) <= 1 for r in rows):
            matching += 1
        if all(r[j][0] >= b or r[j][1] <= a for r in rows):
            separate.append(j + 1)
    return {"matching": matching, "count": len(heads), "separate": separate}


def inspect(page):
    data = {}
    for w, h in ((1360, 920), (390, 844)):
        page.set_viewport_size({"width": w, "height": h})
        page.evaluate("document.fonts.ready.then(()=>true)")
        sample = page.evaluate("""()=>{
           const box=el=>{const b=el.getBoundingClientRect();return [b.left,b.right]}
           const heads=Array.from(document.querySelectorAll('thead tr:first-child th'))
           const rows=Array.from(document.querySelectorAll('#rows > *'))
           return {headers:heads.map(box),labels:heads.map(x=>x.innerText.trim().slice(0,64)),
             rows:rows.map(x=>Array.from(x.querySelectorAll(':scope > td'),box)),
             commonTable:heads.length>0 && rows.length>0 && rows.every(x=>x.closest('table')===heads[0].closest('table')),
             viewport:innerWidth}
        }""")
        data[str(w)] = {"sample": sample, "comparison": compare(sample)}
    return data


def source(root, arm):
    p = root / arm / "bench"
    folder = p / ("r3" if (p / "r3").is_dir() else "r2") / "browser"
    d = audit.load(folder / "assessment.json")
    body = (folder / "product.html.txt").read_bytes() if d["document"] else None
    audit.check(
        body is None or tasks.digest(body) == d["document"], "Different application"
    )
    return d, body


def capture(root, out, arms):
    from playwright.sync_api import sync_playwright

    import acceptance

    data = measured.source_rows(root)
    with sync_playwright() as w:
        for arm in arms:
            meta, body = source(root, arm)
            if body:
                b = acceptance.chrome(w)
                try:
                    audit.check(b.version == meta["chrome"], "Browser changed")
                    observed = measured.probe(b, body, data, None, inspect)
                finally:
                    b.close()
            else:
                observed = None
            output = {
                "arm": arm,
                "document": meta["document"],
                "input": data,
                "observed": observed,
            }
            with (out / (arm + ".json")).open("x") as f:
                json.dump(output, f, indent=2, ensure_ascii=False)
                f.write("\n")


def validate(root, folder, arms):
    data = measured.source_rows(root)
    for arm in arms:
        meta, body = source(root, arm)
        d = audit.load(folder / (arm + ".json"))
        audit.check(
            d["arm"] == arm
            and d["document"] == meta["document"]
            and d["input"] == data,
            "Different application or input",
        )
        info = d["observed"]
        if not body:
            audit.check(info is None, "Missing HTML")
            continue
        prior = audit.load(root / "measured" / (arm + ".json"))
        if "columns" not in info:
            audit.check(
                info.get("error") and "changed" not in prior["observed"], "Missing view"
            )
            print(arm, "not available", info["error"])
            continue
        audit.check(
            info["values"] == prior["observed"].get("changed"), "Different numbers"
        )
        for width in ("1360", "390"):
            record = info["columns"][width]
            audit.check(
                record["sample"]["viewport"] == int(width)
                and type(record["sample"]["commonTable"]) is bool
                and record["comparison"] == compare(record["sample"]),
                "Changed column calculation",
            )
            print(
                arm,
                width,
                record["comparison"],
                "same table",
                record["sample"]["commonTable"],
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=audit.FOLDER)
    p.add_argument("--output", type=Path)
    p.add_argument("--run", action="store_true")
    p.add_argument("--arms", nargs="+", choices=audit.ARMS, default=audit.ARMS)
    opt = p.parse_args()
    if opt.run and not opt.output:
        p.error("Use a new output directory")
    dest = opt.output or opt.source / "columns"
    if opt.run:
        dest.mkdir(exist_ok=True, parents=True)
        capture(opt.source, dest, opt.arms)
    validate(opt.source, dest, opt.arms)
