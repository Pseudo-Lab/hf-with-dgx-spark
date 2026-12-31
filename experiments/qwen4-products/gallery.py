"""Rebuild the inert gallery from summary metadata and original PNGs.

Without --standalone the public report uses relative image paths. Never inline
a product document, script, model-supplied URL or HTML from a model response.
"""

import argparse
import base64
import csv
import hashlib
import json
import re
from pathlib import Path

import audit
import check_local
import columns
import measured
import request_times
import rubric
import tasks

PAGE = audit.FOLDER.parents[1] / "products.html"
NAMES = {
    "native": "원본 BF16",
    "bf16": "KREW BF16",
    "w3": "KREW W3",
    "channel4": "KREW Channel4",
    "sparkles": "Sparkles H2",
    "hibana": "Hibana fast",
}
DATA = '<script type="application/json" id="dataset">'
START = "<script>"


def encode(raw):
    return base64.b64encode(raw).decode("ascii")


def dataset(folder, summary, embed):
    with (folder / "requests.csv").open(newline="") as stream:
        windows = {
            (r["profile"], r["app"], int(r["turn"])): int(r["file_window_ns"])
            for r in csv.DictReader(stream)
        }
    direct = {
        (row["arm"], row["case"]): row for row in audit.load(folder / "direct.json")
    }
    titles = rubric.CORE | rubric.USABILITY
    for extra in rubric.CHANGES.values():
        titles.update(extra)
    data = {
        "diagnosed": (folder / "local-plain.json").exists(),
        "names": NAMES,
        "tasks": tasks.LABELS,
        "titles": titles,
        "arms": {},
        "images": {},
        "sources": {},
    }
    for key in NAMES:
        item = summary["arms"][key]
        sub = {
            "totals": item["totals"],
            "extra": item["extra"],
            "cases": {},
            "phone": {},
        }
        for case, steps in item["cases"].items():
            sub["cases"][case] = []
            local = direct[key, case]
            buttons = local.get("mobile", {}).get("buttons")
            assessed = audit.load(
                folder / key / case / f"r{len(steps)}/browser/assessment.json"
            )
            sub["phone"][case] = {
                "height": assessed["views"].get("mobile", {}).get("scrollHeight"),
                "buttons": None
                if buttons is None
                else sum(b["fullyVisible"] for b in buttons),
                "names": local.get("names", {}).get("stage"),
                "persist": local.get("persist", {}).get("stage"),
                "localDay": local.get("day", {}).get("stage"),
            }
            for rec in steps:
                sub["cases"][case].append(
                    {
                        k: rec[k]
                        for k in (
                            "turn",
                            "tokens",
                            "prompt",
                            "passed",
                            "count",
                            "ns",
                            "test_ns",
                            "accepted",
                            "missed",
                            "complete",
                            "strict",
                        )
                    }
                )
                sub["cases"][case][-1]["window_ns"] = windows[key, case, rec["turn"]]
                name = f"{key}/{case}/r{rec['turn']}/response.txt"
                data["sources"][f"{key}/{case}/{rec['turn']}"] = (
                    "data:text/plain;charset=utf-8;base64,"
                    + encode((folder / name).read_bytes())
                    if embed
                    else "gb10-01/products/" + name
                )
                if not rec["complete"]:
                    continue
                i = rec["turn"]
                for view in ("desktop", "mobile"):
                    suffix = f"{key}/{case}/r{i}/browser/{view}.png"
                    path = folder / suffix
                    if not path.is_file():
                        raise FileNotFoundError(path)
                    data["images"][f"{key}/{case}/{i}/{view}"] = (
                        "data:image/png;base64," + encode(path.read_bytes())
                        if embed
                        else "gb10-01/products/" + suffix
                    )
        live = audit.load(folder / "measured" / (key + ".json"))
        diag = audit.load(folder / "columns" / (key + ".json")).get("observed") or {}
        sub["live"] = {
            "checks": live.get("checks", {}),
            "image": None,
            "geometry": {
                s: v["comparison"] for s, v in diag.get("columns", {}).items()
            },
        }
        if live.get("image"):
            suffix = f"measured/{key}.png"
            sub["live"]["image"] = (
                "data:image/png;base64," + encode((folder / suffix).read_bytes())
                if embed
                else "gb10-01/products/" + suffix
            )
        data["arms"][key] = sub
    return data


def render(source, data):
    if source.count(DATA) != 1 or source.count(START) != 1:
        raise ValueError("Changed the script boundary")
    left, right = source.split(DATA)
    _, end = right.split("</script>", 1)
    script = end.split(START)[1].split("</script>")[0]
    digest = encode(hashlib.sha256(script.encode()).digest())
    left, n = re.subn("'sha256-[^']+'", "'sha256-" + digest + "'", left)
    if n != 1:
        raise ValueError("Missing script policy")
    value = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    value = (
        value.replace("&", r"\u0026").replace("<", r"\u003c").replace(">", r"\u003e")
    )
    return left + DATA + value + "</script>" + end


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=audit.FOLDER)
    parser.add_argument("--page", type=Path, default=PAGE)
    parser.add_argument("--updates", type=Path)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--standalone", type=Path)
    options.add_argument("--write", action="store_true")
    a = parser.parse_args()
    request_times.validate(a.data, False)
    summary = audit.summarize(a.data)
    audit.check(
        summary == audit.load(a.data / "summary.json"), "Check product evidence first"
    )
    check_local.verify(a.data, summary)
    measured.validate(a.data, a.data / "measured", list(NAMES))
    columns.validate(a.data, a.data / "columns", list(NAMES))
    data = dataset(a.data, summary, bool(a.standalone))
    updates = a.updates
    if updates is None and a.data.resolve() == audit.FOLDER.resolve():
        updates = audit.FOLDER.parent / "product-updates"
    if updates is not None:
        import handoff_gallery

        handoff_gallery.include(data, updates, a.data, bool(a.standalone))
    page = render(a.page.read_text(), data)
    if a.standalone:
        with a.standalone.open("x") as out:
            out.write(page)
    else:
        if a.write:
            a.page.write_text(page)
        audit.check(a.page.read_text() == page, "Stale gallery")
    print(len(data["arms"]), "profiles,", len(data["images"]), "screenshots")


if __name__ == "__main__":
    main()
