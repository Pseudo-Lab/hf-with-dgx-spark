"""Verify independent 128-request decoding and two 64-request calls on CPU."""

import argparse
import csv
import io
import json
from pathlib import Path
from statistics import median

import batch_check as batch
import evidence as ev
import many_check as many
import prefill_group_check as prefill

OUT = ev.OUT.parent / "batch128"
SOURCES = prefill.SOURCES | {"batch128_run.py", "batch128_check.py"}
ORDER = (64, 128, 128, 64)
TILES = (8, 32, 32, 8)
ATTN = (16, 32, 32, 16)
MIXER = (False, True, True, False)
N = 128


def extra():
    # The original trial used midpoints. Fill the left endpoints without
    # looking at answers, output lengths or routing information.
    ids = []
    for i in range(32):
        ids.extend((i * 250 // 32, 250 + 2 * (i * 100 // 32) + (1 - i % 2)))
    return ids


def selected():
    return many.selected() + extra()


def groups(step, *, tiles=0):
    if type(tiles) is not int or tiles not in (0, 64, 128):
        raise ValueError("A slot comparison requires 64 or 128 requests")
    if type(step) is not int or not 0 <= step < len(ORDER):
        raise ValueError("Expected a pass from the ABBA schedule")
    ids = list(range(N))
    if step >= 2:
        ids.reverse()
    w = tiles or ORDER[step]
    return [ids[p : p + w] for p in range(0, N, w)]


def reference(old, new, base, answers, git):
    size = many.audit_reference(old, base, answers, git)
    rows = [answers["results"][i] for i in selected()]
    ev.check(
        new["answers_sha256"] == answers["verified"]
        and new["selection"] == extra()
        and len({r["ids_sha256"] for r in rows}) == N
        and len({r["row"] for r in rows if r["task"] != "kmmlu"}) == 64
        and [r["task"] for r in rows]
        == ["kmmlu", "ko", "kmmlu", "en"] * 16 + ["kmmlu", "en", "kmmlu", "ko"] * 16,
        "The two selections must contain 128 distinct, balanced prompts",
    )
    prompts = []
    for sample, row in zip(new["fixed"], rows[64:], strict=True):
        n = sample["prompt"]
        ev.check(
            type(n) is int and 13 <= n <= 2049 - batch.COUNT, "Invalid input length"
        )
        prompts.append({"prompt_tokens": n, "ids_sha256": row["ids_sha256"]})
    return size + batch.audit_native(new, base, prompts, git, sources=SOURCES)


def check_setup(row, step):
    separate = step in (0, 3)
    sizes = list(range(11, 11 + N))
    expected = sizes * 3 if separate else sizes[::16]
    ev.check(
        row["setup"] == ("separate" if separate else "chains")
        and row["lengths"] == expected
        and row["positions"] == sizes * (1 if separate else 2)
        and all(type(v) is int for v in row["lengths"] + row["positions"]),
        "Missing or reordered synthetic prefill or decode",
    )


def check_mixer(row, step, *, attn):
    expected = MIXER[step]
    calls = ["mixer_down128", "mixer_up64"] * 81 if expected else []
    ev.check(
        attn and row.get("rust_mixer") is expected and row.get("mixer_calls") == calls,
        "Mixer kernel count, order or control changed",
    )


def check_attention(row, step, *, screen, mixer=False):
    expected = 32 if mixer else ATTN[step]
    calls = (["panel_joint"] * 12 + ["panel_query"] * 4) * 10 if expected == 32 else []
    ev.check(
        not screen
        and type(row.get("attn_tile")) is int
        and row["attn_tile"] == expected
        and row.get("panels") == calls,
        "Attention panel order, count or control changed",
    )


def check_screen(row, tiles, chains, step, *, attn=False):
    expected = 32 if attn else TILES[step]
    ev.check(
        tiles == 128
        and not chains
        and type(row.get("panel")) is int
        and row["panel"] == expected
        and type(row.get("wide_projected")) is int
        and row["wide_projected"] == (N * (batch.COUNT - 1) if expected == 32 else 0),
        "Panel size, number of wide projections or screen control changed",
    )


def check_row(
    row,
    fixed,
    step,
    storage,
    *,
    tiles=0,
    chains=False,
    screen=False,
    attn=False,
    mixer=False,
):
    if mixer:
        check_mixer(row, step, attn=attn)
    else:
        ev.check(
            "mixer_calls" not in row and "rust_mixer" not in row,
            "Unexpected mixer experiment",
        )
    if attn:
        check_attention(row, step, screen=screen, mixer=mixer)
    else:
        ev.check(
            "panels" not in row and "attn_tile" not in row,
            "Unexpected attention experiment",
        )
    if screen or attn:
        check_screen(row, tiles, chains, step, attn=attn)
    else:
        ev.check(
            "panel" not in row and "wide_projected" not in row,
            "Unexpected screen comparison",
        )
    if chains:
        ev.check(tiles == 128, "Preflight comparison requires 128 slots")
        check_setup(row, step)
    else:
        ev.check("setup" not in row, "Unexpected setup experiment")
    schedule = groups(step, tiles=tiles)
    if tiles:
        tile = 32 if chains or screen or attn else TILES[step]
        name = "exp" if tile == 8 else "tiled"
        ev.check(
            type(row.get("tile")) is int
            and row["tile"] == tile
            and row.get("projections") == [name + "_up", name + "_down"] * 40,
            "Wrong expert tile or captured kernels",
        )
    else:
        ev.check(
            "tile" not in row and "projections" not in row, "Unexpected tile comparison"
        )
    expected = [fixed[i] for part in schedule for i in part]
    calls = [prefill.calls([fixed[i]["prompt"] for i in part], 8) for part in schedule]
    numeric = (
        "step",
        "width",
        "prefill",
        "screened",
        "peak_bytes",
        "reserved_bytes",
        "plans",
        "routed",
    )
    ev.check(
        all(type(row[k]) is int for k in numeric)
        and row["step"] == step
        and row["width"] == (tiles or ORDER[step])
        and row["combined"] is True
        and row["prefill"] == 8
        and row["screened"] == (batch.COUNT - 1) * N
        and row["full"] == ev.fingerprint(expected)
        and row["groups"] == calls
        and all(type(n) is int for part in row["groups"] for n in part)
        and row["plans"] == 40 * sum(n > 1 for part in calls for n in part)
        and row["routed"] == 40 * sum(map(len, calls))
        and row["reserved_bytes"] >= row["peak_bytes"] > storage
        and many.positive(row["setup_s"])
        and len(row["timed"]) == len(schedule),
        "Request order, route counts, timing, storage or full proof changed",
    )
    batch.validate_groups(row["timed"], fixed, schedule)


def rates(calls, width):
    rows = [r for row in calls for r in row["timed"]]
    adjusted, ends = [], []
    for row in calls:
        delay = 0
        for call in row["timed"]:
            adjusted.extend([delay + call["ttft_ms"]] * width)
            delay += call["total_ms"]
            ends.extend([delay] * width)
    return {
        **batch.rates(rows, width, requests=len(calls) * N),
        "submitted_first_ms": median(adjusted),
        "submitted_last_ms": median(ends),
        "peak_bytes": max(r["peak_bytes"] for r in calls),
        "reserved_bytes": max(r["reserved_bytes"] for r in calls),
    }


REPEATS = 4
REPLAY_ORDER = tuple(8 if key == "A" else 32 for key in "ABBABAABBAABABBA")


def projection_summary(probe, fixed):
    ev.check(
        probe["proof"] == ev.fingerprint(fixed) and len(probe["layers"]) == 40,
        "Wrong instrumented proof",
    )
    totals = {8: 0, 32: 0}
    jobs = {8: 0, 32: 0}
    layers = []
    for i, row in enumerate(probe["layers"]):
        hist = row["histogram"]
        ev.check(
            len(hist) == 256
            and all(type(n) is int and 0 <= n <= 128 for n in hist)
            and sum(hist) == 1024
            and len(row["inputs"]) == 3
            and len(row["outputs"]) == 2
            and {str(t): sum((n + t - 1) // t for n in hist) for t in (8, 32)}
            == row["jobs"]
            and all(type(x) is int for x in row["jobs"].values())
            and tuple(t for t, _ in row["us"]) == REPLAY_ORDER
            and all(type(t) is int and many.positive(v) for t, v in row["us"]),
            "Wrong histogram, job count or replay order",
        )
        for sha in row["inputs"] + row["outputs"]:
            ev.sha(sha)
        med = {t: median(us for key, us in row["us"] if key == t) for t in (8, 32)}
        for key, value in med.items():
            totals[key] += value
            jobs[key] += row["jobs"][str(key)]
        layers.append(
            {
                "layer": i,
                "jobs8": row["jobs"]["8"],
                "jobs32": row["jobs"]["32"],
                "us8": med[8],
                "us32": med[32],
                "speedup": med[8] / med[32],
            }
        )
    return {
        "layers": layers,
        "us8": totals[8],
        "us32": totals[32],
        "speedup": totals[8] / totals[32],
        "jobs8": jobs[8],
        "jobs32": jobs[32],
        "faster": sum(r["speedup"] > 1 for r in layers),
        "bf16_per_method": 128 * 8 * 3072 * 40,
    }


def report(
    data,
    old,
    new,
    base,
    target,
    answers,
    *,
    git,
    tiles=0,
    chains=False,
    screen=False,
    attn=False,
    mixer=False,
):
    size = reference(old, new, base, answers, git)
    batch.header(data, target, git, sources=SOURCES)
    many.layout(data, target)
    ev.check(
        data["profile"] == target["profile"] == "lossless-plus"
        and data["weights"] == target["weights"]
        and data["references"] == [old["verified"], new["verified"]]
        and data["answers_sha256"] == answers["verified"]
        and (
            (
                tiles
                and all(
                    data["sources"][k] == new["sources"][k]
                    for k in SOURCES - {"batch128_check.py", "batch128_run.py"}
                )
            )
            or (data["sources"] == new["sources"] and data["build"] == new["build"])
        )
        and len({v["kernel"]["commit"] for v in data["build"].values()}) == 1
        and len(data["runs"]) == len(ORDER),
        "Mismatched 128-request control",
    )
    fixed = old["fixed"] + new["fixed"]
    lines = []
    for i, row in enumerate(data["runs"]):
        check_row(
            row,
            fixed,
            i,
            data["storage"]["total"],
            tiles=tiles,
            chains=chains,
            screen=screen,
            attn=attn,
            mixer=mixer,
        )
        lines.append(
            {
                "step": i,
                "width": row["width"],
                **({"tile": row["tile"]} if tiles else {}),
                **(
                    {
                        "rust_mixer": row["rust_mixer"],
                        "mixer_calls": len(row["mixer_calls"]),
                    }
                    if mixer
                    else {}
                ),
                **(
                    {"attn_tile": row["attn_tile"], "captures": len(row["panels"])}
                    if attn
                    else {}
                ),
                **(
                    {"panel": row["panel"], "wide_projected": row["wide_projected"]}
                    if screen or attn
                    else {}
                ),
                **(
                    {
                        "setup": row["setup"],
                        "prefills": len(row["lengths"]),
                        "steps": len(row["positions"]),
                    }
                    if chains
                    else {}
                ),
                "setup_s": row["setup_s"],
                **rates([row], row["width"]),
            }
        )
    if chains:
        key, a, b = "setup", "separate", "chains"
    elif mixer:
        key, a, b = "rust_mixer", False, True
    elif attn:
        key, a, b = "attn_tile", 16, 32
    else:
        key = "panel" if screen else "tile" if tiles else "width"
        a, b = (8, 32) if tiles else (64, 128)
    aggregate = {
        str(q): rates([r for r in data["runs"] if r[key] == q], tiles or q)
        for q in (a, b)
    }

    if chains:
        for mode in (a, b):
            pair = [r for r in lines if r[key] == mode]
            stats = aggregate[mode]
            stats["setup_s"] = sum(x["setup_s"] for x in pair) / 2
            stats["first_batch_s"] = stats["setup_s"] + stats["wall_seconds"] / 2
        for r in lines:
            r["first_batch_s"] = r["setup_s"] + r["wall_seconds"]

    def ratio(a, b):
        return {
            k: b[k] / a[k]
            for k in (
                "wall_tok_s",
                "decode_tok_s",
                "slot_tok_s",
                "submitted_first_ms",
                "submitted_last_ms",
                *(("setup_s", "first_batch_s") if chains else ()),
            )
        }

    return lines, {
        "aggregate": aggregate,
        "ratios": [
            ratio(lines[0], lines[1]),
            ratio(lines[3], lines[2]),
            ratio(aggregate[str(a)], aggregate[str(b)]),
        ],
        "requests": N * len(ORDER),
        "tokens": N * batch.COUNT * len(ORDER),
        "logits": N * batch.COUNT * len(ORDER) * ev.V,
        "state_elements": size * len(ORDER),
        **(
            {"probe": projection_summary(data["probe"], fixed)}
            if tiles == 128 and not chains and not screen and not attn
            else {}
        ),
    }


def main(a):
    base, target, answers = many.controls(a.records, a.holdout, a.git)
    old = ev.read(a.many / "reference.json")
    new = ev.read(a.out / "reference.json")
    if a.mixer:
        a.attention = True
    if a.chains or a.screen or a.attention:
        a.tiles = 128
    name = (
        "mixer"
        if a.mixer
        else "attention"
        if a.attention
        else "screen"
        if a.screen
        else "chains"
        if a.chains
        else f"tiles{a.tiles}"
        if a.tiles
        else "summary"
    )
    data = ev.read(a.out / (name + ".json" if a.tiles else "fixed.json"))
    rows, summary = report(
        data,
        old,
        new,
        base,
        target,
        answers,
        git=a.git,
        tiles=a.tiles,
        chains=a.chains,
        screen=a.screen,
        attn=a.attention,
        mixer=a.mixer,
    )
    buff = io.StringIO()
    writer = csv.DictWriter(buff, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    for filename, expected in [
        (name + ".csv", buff.getvalue()),
        (
            (name + "-summary" if a.tiles else name) + ".json",
            json.dumps(summary, indent=2, allow_nan=False) + "\n",
        ),
    ]:
        path = a.out / filename
        if a.write:
            path.write_text(expected)
        ev.check(path.read_text() == expected, "Outdated " + filename)
    print(buff.getvalue(), end="")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path, nargs="?", default=OUT)
    cli.add_argument("--many", type=Path, default=many.OUT)
    cli.add_argument("--records", type=Path, default=ev.OUT)
    cli.add_argument("--holdout", type=Path, default=ev.OUT.parent / "holdout")
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--tiles", type=int, choices=(64, 128), default=0)
    mode.add_argument("--chains", action="store_true")
    mode.add_argument("--screen", action="store_true")
    mode.add_argument("--attention", action="store_true")
    mode.add_argument("--mixer", action="store_true")
    cli.add_argument("--git", action="store_true")
    cli.add_argument("--write", action="store_true")
    main(cli.parse_args())
