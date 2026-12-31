"""Hold out the original pair of timers and several multi-pack purchases."""

import re
from decimal import Decimal

import patch_plan as plan
import tasks

SCREENS = {"desktop": (1360, 920), "mobile": (390, 844)}
ORDERS = [
    ["모임 컵", 3, 14, 350, 4],
    ["종이 가방", 9, 22, 1150, 6],
    ["드립지", 2, 16, 230, 7],
    ["원두", 3, 4, 2700, 8],
    ["접시", 15, 10, 1200, 5],
]


def dataset(source, case):
    if case == "stock":
        return [r.copy() for r in ORDERS]
    plan.check(case == "bench", "Unknown test")
    rows = []
    for arm, title in (("native", "원본"), ("bf16", "KREW")):
        attempts = plan.read(source / arm / "run.json")["attempts"]
        for n, label in ((2, "기능"), (3, "수정")):
            trial = next(t for t in attempts if t["case"] == "bench" and t["turn"] == n)
            doc = source / arm / "bench" / f"r{n}" / "tokens.json"
            plan.check(tasks.digest(doc.read_bytes()) == trial["raw"], "Source clock")
            d = plan.read(doc)
            ns = d["timing"]["total_ns"]
            rows.append(
                [
                    title + " " + label,
                    len(d["output_ids"]),
                    f"{ns // 10**9}.{ns % 10**9:09}",
                    True,
                ]
            )
    plan.check(
        [r[1] for r in rows] == [2764, 2781] * 2
        and [r[2] for r in rows]
        == ["213.393170961", "213.367098648", "24.413717962", "23.356047124"],
        "Different BF16 requests",
    )
    return rows


def displayed(text, seconds):
    values = re.findall(r"(?<![0-9.])[0-9]+(?:\.[0-9]+)?(?![0-9.])", text)
    return any(Decimal(v) == Decimal(seconds) for v in values if len(v) < 48)


def check_record(record, case, source, folder):
    plan.check(
        record["case"] == case and record["rows"] == dataset(source, case),
        "Different tickets",
    )
    plan.check(set(record["views"]) == set(SCREENS), "Missing screen")
    for form, size in SCREENS.items():
        row = record["views"][form]
        status = row["status"]
        good = status["failure"] is None
        plan.check(
            good == (status["stage"] == "complete") and row["viewport"] == list(size),
            "Incomplete acceptance",
        )
        path = folder / (form + "-ticket.png")
        if row["image"] is not None:
            plan.check(tasks.digest(path.read_bytes()) == row["image"], "Wrong screen")
        else:
            plan.check(not path.exists() and not good, "Missing acceptance image")
        if good:
            plan.check(
                len(row["text"]) == len(record["rows"])
                and all(
                    z[0] in t for z, t in zip(record["rows"], row["text"], strict=True)
                ),
                "Missing text",
            )
            if case == "bench":
                plan.check(
                    all(
                        displayed(t, z[2])
                        for z, t in zip(record["rows"], row["text"], strict=True)
                    ),
                    "Clipped time precision",
                )
    return {form: row["status"]["failure"] for form, row in record["views"].items()}
