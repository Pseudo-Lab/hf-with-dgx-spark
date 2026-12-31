"""Check the offline KMMLU review page against all four paired model records."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
DATA = HERE / "gb10-01" / "new-subjects"
HTML = HERE / "subject-choices.html"
OPEN = '<script id="paired" type="application/json">'
NAMES = ("reference", "lossless", "parity", "packet")
EXPECTED = "efd3e7cfaffc5d60fce367e70d7689539a740b62cb650cdae04e8531264aef7f"


def require(value, msg):
    if not value:
        raise ValueError(msg)


def read(path):
    return json.loads(path.read_bytes())


def stamp(doc):
    return hashlib.sha256(
        json.dumps(doc, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def rows(data, plan):
    require(
        stamp(plan) == EXPECTED and tuple(plan["arms"]) == NAMES,
        "Unexpected KMMLU revision",
    )
    require(
        data["reference"]["proof"] == data["lossless"]["proof"],
        "Different BF16 answers, logits or caches",
    )
    checks = []
    for name in NAMES:
        v = data[name]
        require(v["selection"] == EXPECTED and v["route"] == name, "Wrong group")
        require(
            v["verified"] == stamp({k: x for k, x in v.items() if k != "verified"}),
            "Unverified timing or answer",
        )
        checks.append(zip(v["proof"], v["timed"], strict=True))
    out = []
    for item, *runs in zip(plan["items"], *checks, strict=True):
        # ID classes are local to this question. No prompts, answers or choices leave the checker.
        classes = {}
        ref = runs[0][0]
        a, b, *_ = sorted(ref["letters"], reverse=True)
        margin = int(a - b >= 1) + int(a - b >= 4)
        row = [item[1], item[2], margin]
        for answer, t in runs:
            require(
                answer["input"] == item[3]
                and all(
                    t[k] == answer[k] for k in ("input", "tokens", "output", "eos")
                ),
                "Mismatched timed output",
            )
            require(
                0 < t["first"] <= t["last"] <= t["total"] < 2**53, "Bad nanoseconds"
            )
            flags = 0
            for j, k in enumerate(
                ("correct", "first_correct", "choice_correct", "eos")
            ):
                require(type(answer[k]) is bool, "Non-boolean grade")
                if answer[k]:
                    flags |= 1 << j
            flags |= 16 * (answer["letter"] == "other")
            cls = classes.setdefault(answer["output"], len(classes))
            row.append([flags, answer["tokens"], t["first"], t["total"], cls])
        out.append(row)
    require(len(out) == 1000, "Missing questions")
    return out


def totals(pairs, j, grade):
    require(j in (1, 2, 3) and grade in (0, 1, 2), "Unknown route or metric")

    def score(q, i):
        return bool(q[3 + i][0] & (1 << grade))

    gains = sum(score(q, j) and not score(q, 0) for q in pairs)
    lost = sum(score(q, 0) and not score(q, j) for q in pairs)
    correct = sum(score(q, j) for q in pairs)
    return {
        "n": len(pairs),
        "correct": correct,
        "gained": gains,
        "lost": lost,
        "unchanged": sum(q[3 + j][4] == 0 for q in pairs),
        "seconds": sum(q[3 + j][3] for q in pairs) / 1e9,
        "first_ms": median(q[3 + j][2] for q in pairs) / 1e6,
        "limit": sum(not q[3 + j][0] & 8 for q in pairs),
        "other": sum(bool(q[3 + j][0] & 16) for q in pairs),
    }


def derive(folder=DATA):
    p = read(folder / "selection.json")
    d = {k: read(folder / (k + ".json")) for k in NAMES}
    result = read(folder / "summary.json")
    records = rows(d, p)
    for j, name in enumerate(NAMES[1:], 1):
        obs = totals(records, j, 0)
        v = result["arms"][name]
        a = v["answers"]
        c = v["changes"]
        freq = v["rates"]
        require(
            obs
            == {
                "n": a["n"],
                "correct": a["correct"],
                "gained": c["gains"],
                "lost": c["losses"],
                "unchanged": c["same_ids"],
                "seconds": freq["seconds"],
                "first_ms": freq["median_first_ms"],
                "limit": a["limit"],
                "other": a["unreadable"],
            },
            "Different answer summary",
        )
        for k, key in enumerate(("first", "choice"), 1):
            require(totals(records, j, k)["correct"] == a[key], "Changed diagnostic")
        for i, subject in enumerate(p["subjects"]):
            local = totals(records[i * 100 : (i + 1) * 100], j, 0)
            s = v["subjects"][subject]
            require(
                [local[k] for k in ("correct", "gained", "lost", "unchanged")]
                == [s[k] for k in ("correct", "gains", "losses", "same_ids")],
                "Different subjects",
            )
    return records


def verify(path, folder, write=False):
    text = path.read_text()
    require(text.count(OPEN) == 1, "Missing embedded data")
    prefix, rest = text.split(OPEN)
    _, suffix = rest.split("</script>", 1)
    payload = json.dumps(derive(folder), allow_nan=False, separators=(",", ":"))
    expected = prefix + OPEN + payload + "</script>" + suffix
    if write:
        path.write_text(expected)
    require(path.read_text() == expected, "Refresh the embedded data with --write")
    print("Verified 4,000 timed answers across ten subjects")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--html", type=Path, default=HTML)
    p.add_argument("--folder", type=Path, default=DATA)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    verify(a.html, a.folder, a.write)
