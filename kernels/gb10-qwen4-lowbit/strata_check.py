"""Recompute GB10 Strata single-request rates from the public process table."""

import argparse
import hashlib
import json
import re
from pathlib import Path
from statistics import median
from urllib.request import Request, urlopen

import evidence as ev

FOLDER = ev.OUT.parent / "strata"
URL = "https://github.com/Niko1221/Strata/issues/10072"
CHANGE = "a197d84edfa47b2efae9672566fab018b4378fa4"
PATTERN = "ABBAABBA"
NAMES = ("code", "diary")
STEPS = 256
INPUT_LENGTHS = (45, 52)
PROMPTS = (
    "6383b55547eeb3980f69ec63ecf5357d2ddb6604b3dd27e979aa75bfea4ecf5f",
    "01b0f53e7cbf8c03c38dcdb2a4224224013c2976ba41c1a25613f9090a9e5371",
)


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def parse(body, stamp):
    rows = []
    for tag, left, right in re.findall(
        r"^\| ([AB]) \| ([^|\n]+) \| ([^|\n]+) \|$", body.replace("\r", ""), re.MULTILINE
    ):
        row = [tag]
        for field in (left, right):
            triples = []
            for item in field.split(", "):
                m = re.fullmatch(r"(\d+) \((\d+)/(\d+)\)", item)
                ev.check(
                    m is not None, "Expected generation ms and accepted/proposed counts"
                )
                triples.append([int(x) for x in m.groups()])
            row.append(triples)
        rows.append(row)
    prompts = re.findall(r"^\d+\. `([^`]+)` → `([a-f0-9]{64})`", body, re.MULTILINE)
    ev.check(len(prompts) == 2 and CHANGE in body, "Unexpected external study")
    return {
        "source": URL,
        "candidate": CHANGE,
        "observed": stamp,
        "pairs": rows,
        "answers": [p[1] for p in prompts],
        "prompts": [digest(p[0]) for p in prompts],
    }, [p[0] for p in prompts]


def read_public():
    request = Request(
        "https://api.github.com/repos/Niko1221/Strata/issues/10072",
        headers={
            "Accept": "application/vnd.github+json",
            "User-Agent": "KREW-Qwen4-GB10",
        },
    )
    with urlopen(request, timeout=25) as response:
        issue = json.loads(response.read(512 * 1024))
    ev.check(issue["html_url"] == URL, "Wrong issue")
    return parse(issue["body"], issue["updated_at"])


def paired(tags, times):
    ev.check(
        "".join(tags) == PATTERN and len(times) == 8, "Expected four reversed pairs"
    )
    rates = [median(STEPS * 1000 / ms for ms in row) for row in times]
    grouped = {
        tag: [v for k, v in zip(tags, rates, strict=True) if tag == k] for tag in "AB"
    }
    a, b = grouped["A"], grouped["B"]
    gains = [100 * (y / x - 1) for x, y in zip(a, b, strict=True)]
    medians = {arm: median(values) for arm, values in grouped.items()}
    return {
        "per_process": rates,
        "median": medians,
        "gain_pct": gains,
        "median_gain_pct": median(gains),
        "ratio_pct": 100 * (medians["B"] / medians["A"] - 1),
        "omit_pair_pct": [median(gains[:i] + gains[i + 1 :]) for i in range(4)],
    }


def compute(data):
    ev.check(
        data["source"] == URL
        and data["candidate"] == CHANGE
        and data["prompts"] == list(PROMPTS)
        and len(set(data["answers"])) == 2
        and len(data["answers"]) == 2,
        "Different engine, prompts or output fingerprints",
    )
    for token in data["answers"]:
        ev.sha(token)
    tags = []
    rows = {name: [] for name in NAMES}
    for arm, left, right in data["pairs"]:
        tags.append(arm)
        for group, n, name in zip((left, right), (3, 2), NAMES, strict=True):
            ev.check(len(group) == n, "Missing generation")
            for ms, a, p in group:
                ev.check(
                    all(type(x) is int for x in (ms, a, p))
                    and ms > 0
                    and 0 <= a <= min(p, STEPS)
                    and p > 0,
                    "Invalid count or time",
                )
            rows[name].append(group)
    out = {}
    for name, groups in rows.items():
        result = paired(tags, [[z[0] for z in row] for row in groups])
        pooled = {}
        for k in "AB":
            obs = [
                x
                for tag, row in zip(tags, groups, strict=True)
                if tag == k
                for x in row
            ]
            ms, a, p = (sum(col) for col in zip(*obs, strict=True))
            pooled[k] = {
                "requests": len(obs),
                "ms": ms,
                "accepted": a,
                "proposed": p,
                "fraction": a / p,
                "tok_s": len(obs) * STEPS * 1000 / ms,
            }
        out[name] = {**result, "pooled": pooled}
    return {
        "source_sha256": ev.fingerprint(data),
        "generation_tokens": 40 * STEPS,
        "prompts": out,
    }


def verify(folder=FOLDER):
    data = ev.read(folder / "source.json")
    out = compute(data)
    ev.check(out == ev.read(folder / "summary.json"), "Changed Strata summary")
    return data, out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=FOLDER)
    p.add_argument(
        "--fetch", action="store_true", help="Also check the public issue over HTTPS"
    )
    p.add_argument(
        "--inputs",
        type=Path,
        help="With --fetch only, save the two prompt strings to a new private JSON file",
    )
    a = p.parse_args()
    data, out = verify(a.folder)
    if a.inputs and not a.fetch:
        p.error("--inputs requires --fetch")
    if a.fetch:
        observed, text = read_public()
        ev.check(
            observed == data,
            "The upstream table has changed. Inspect it before using new inputs.",
        )
        if a.inputs:
            with a.inputs.open("x") as f:
                json.dump(text, f, ensure_ascii=False)
    for name, z in out["prompts"].items():
        print(name, z["median"], z["median_gain_pct"], z["gain_pct"])
