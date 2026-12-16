"""Verify 400-token sparkDash and independent Korean responses on a CPU."""

import argparse
import csv
import io
from pathlib import Path
from statistics import median

import dash_inputs as spec
import evidence as ev
import retrieval_check
import search_check

OUT = ev.OUT.parent / "dash"
SOURCES = {
    "dash_check.py",
    "dash_inputs.py",
    "dash_run.py",
    "record.py",
    "quality.py",
    "accuracy.py",
    "evidence.py",
    "benchmark_model.py",
    "retrieval_check.py",
    "public_original.py",
    "search_check.py",
    "study.py",
    "summarize.py",
    "experiment.py",
    "trace_check.py",
}


# Each later experiment includes all verifier features to its right.
ATTENTION = ("attention", "mixer")
OCTET = ("octet", *ATTENTION)
PANELS = ("panels", *OCTET)
TILES = ("tiles", *PANELS)
QUAD = ("quad", *TILES)
DOUBLE = ("double", *QUAD)
SERIES = ("series", *DOUBLE)
WIDE = ("wide", *SERIES)


def order(
    native,
    *,
    wide=False,
    series=False,
    double=False,
    quad=False,
    tiles=False,
    panels=False,
    octet=False,
    attention=False,
    mixer=False,
):
    ev.check(not mixer or attention, "Mixer trial requires both wide attention graphs")
    if attention:
        ev.check(
            octet
            and wide
            and series
            and double
            and quad
            and not panels
            and not tiles
            and not native,
            "Needs both 128-position graphs",
        )
        pair = ("attention", "mixer") if mixer else ("octet", "attention")
        return [pair[int(v == "B")] for v in "ABBABAAB"]
    if octet:
        ev.check(
            wide
            and series
            and double
            and quad
            and not panels
            and not tiles
            and not native,
            "Needs a wide screen and one quad control",
        )
        return ["panels" if v == "A" else "octet" for v in "ABBABAAB"]
    if panels:
        ev.check(
            wide and series and double and quad and not tiles and not native,
            "Needs one tiled quad model",
        )
        return ["tiles" if v == "A" else "panels" for v in "ABBABAAB"]
    if tiles:
        ev.check(
            wide and series and double and quad and not native, "Needs a quad reference"
        )
        return ["quad" if key == "A" else "tiles" for key in "ABBABAAB"]
    if quad:
        ev.check(wide and series and double and not native, "Needs a double reference")
        return ["double" if key == "A" else "quad" for key in "ABBABAAB"]
    if double:
        ev.check(wide and series and not native, "Needs a series reference")
        return ["series" if key == "A" else "double" for key in "ABBABAAB"]
    if series:
        ev.check(wide and not native, "Series trials require 16-position verification")
        return ["wide" if key == "A" else "series" for key in "ABBABAAB"]
    if wide:
        ev.check(not native, "Wide trials use the original reference")
        return [{"A": "mtp", "B": "reuse", "C": "wide"}[i] for i in "ABCCBACBAABC"]
    return (
        ["reference"] * 3
        if native
        else ["mtp", "reuse", "reuse", "mtp", "mtp", "reuse"]
    )


def rate(row):
    return (row["tokens"] - 1) * 1e9 / (row["last_ns"] - row["first_ns"])


def events(rows, n, limit, method):
    octet = method in OCTET
    if method in TILES:
        method = "quad"
    remaining = limit - 1
    confirmed = 1
    drafted = matched = copied = hits = blocks = 0
    previous_match = 0
    for event in rows:
        d, k, m, c = event
        ev.check(
            all(type(v) is int for v in event)
            and 1 <= k <= d <= remaining - 1
            and (
                d <= 7
                or (
                    method in ("wide", "series", "double", "quad")
                    and confirmed >= 24
                    and d == k == 15
                    and c == 14
                )
                or (
                    method in ("double", "quad")
                    and previous_match >= 15
                    and d == k == 31
                    and c == 30
                )
                or (
                    method == "quad"
                    and previous_match >= 31
                    and d == k
                    and c == d - 1
                    and (d == 63 or (octet and d == 127))
                )
            )
            and d - k <= 1
            and 0 <= m <= k
            and (
                c == 0
                or (
                    method in ("reuse", "wide", "series", "double", "quad")
                    and k == d == c + 1
                    and c >= 3
                    and confirmed >= 16
                )
            ),
            "Invalid proposal or history",
        )
        previous_match = k if k == m else 0
        confirmed += m + 1
        remaining -= m + 1
        drafted += d
        matched += m
        copied += c
        if c:
            hits += max(m - 1, 0)
            blocks += 1
    ev.check(
        (method == "reference" and not rows)
        or (
            method in ("mtp", "reuse", "wide", "series", "double", "quad")
            and (
                confirmed == n or (remaining == 1 and n == limit and n == confirmed + 1)
            )
        ),
        "Incomplete target steps",
    )
    return {
        "blocks": len(rows),
        "matched": matched,
        "proposals": drafted,
        "neural_steps": drafted - copied,
        "copy_blocks": blocks,
        "copied": copied,
        "copied_matches": hits,
    }


def captures(traces):
    ev.check(
        traces
        == {
            "quad": ["exp_up", "exp_down"] * 80,
            "tiles": ["tiled_up", "tiled_down"] * 80,
        },
        "Unexpected 32/64-position expert graphs",
    )


def panel_capture(names, *, octet=False):
    ev.check(
        names == ["tiled_up", "tiled_down"] * (120 if octet else 80),
        "Unexpected panel expert graphs",
    )


def verify64(records, methods, expected):
    """Require independent, untimed 64-position coverage in both linked arms."""
    ev.check(
        set(records) == set(methods) and len(records) == 2,
        "Missing 64-position control",
    )
    schedule = {}
    for key, row in records.items():
        items = row["events"]
        events(items, expected["tokens"], spec.LIMITS["code"], "quad")
        ev.check(
            row["proof"] == expected
            and row["rust_mixer"] is (key == "mixer")
            and type(row["attn_tile"]) is int
            and row["attn_tile"] == (16 if key == "octet" else 32)
            and type(row["expert_tile"]) is int
            and row["expert_tile"] == 32
            and any(n == 63 for _, n, _, _ in items)
            and schedule.setdefault("code", items) == items,
            "Changed 64-position replay, geometry or code output",
        )


def linked_panels(records, *, mixer=False):
    keys = {"attention", "mixer"} if mixer else {"octet", "attention"}
    ev.check(set(records) == keys, "Missing linked attention control")
    expected = []
    for width in (32, 64, 128):
        for layer in range(40):
            rule = "panel_query" if layer % 4 == 3 else "panel_joint"
            expected.extend([rule] * (width // 32))
    for key, trace in records.items():
        panel_capture(trace["experts"], octet=True)
        ev.check(
            trace["attention"] == (expected if key in ATTENTION else []),
            "Incorrect linked QKV+Z or sparse query geometry",
        )

        if mixer:
            calls = (
                [
                    name
                    for width in (32, 64, 128)
                    for _ in range(81)
                    for name in (f"mixer_down{width}", f"mixer_up{min(64, width)}")
                ]
                if key == "mixer"
                else []
            )
            ev.check(trace.get("mixer") == calls, "Wrong residual mixer captures")
        else:
            ev.check("mixer" not in trace, "Unexpected residual mixer")


def linked_widths(run, *, mixer=False):
    expected = 32 if run["method"] in ATTENTION else 16
    if mixer:
        active = run["method"] == "mixer"
        flags = run.get("rust_mixer")
        ev.check(
            flags == [False, active, active, active]
            and all(type(v) is bool for v in flags),
            "Wrong residual mixer graphs",
        )
    else:
        ev.check("rust_mixer" not in run, "Unexpected residual mixer graphs")
    widths = run["attn_tiles"]
    ev.check(
        widths == [16, expected, expected, expected]
        and all(type(k) is int for k in widths),
        "Wrong attention input tile sizes",
    )


def panel_events(row, mode):
    expected = (
        sum(n + 1 for _, n, _, _ in row["events"] if n in (15, 31, 63, 127))
        if mode in PANELS
        else 0
    )
    ev.check(
        type(row.get("wide_projected")) is int and row["wide_projected"] == expected,
        "Wrong wide screen coverage",
    )


def audit(data, base, old, *, git):
    native = old is None
    tiles = data["mode"] == "tiles"
    panels = data["mode"] == "panels"
    mixer = data["mode"] == "mixer"
    attention = data["mode"] in ATTENTION
    octet = attention or data["mode"] == "octet"
    quad = tiles or panels or octet or data["mode"] == "quad"
    double = quad or data["mode"] == "double"
    series = double or data["mode"] == "series"
    wide = series or data["mode"] == "wide"
    expected = order(
        native,
        wide=wide,
        series=series,
        double=double,
        quad=quad,
        tiles=tiles,
        panels=panels,
        octet=octet,
        attention=attention,
        mixer=mixer,
    )
    retrieval_check.provenance(data, base, SOURCES, git, builds=search_check.BUILDS)
    ev.check(
        len({b["kernel"]["commit"] for b in data["build"].values()}) == 1
        and data["traces"] == ev.fingerprint(base["traces"])
        and data["source"] == spec.SOURCE
        and data["mode"]
        == (
            "reference"
            if native
            else "mixer"
            if mixer
            else "attention"
            if attention
            else "octet"
            if octet
            else "panels"
            if panels
            else "tiles"
            if tiles
            else "quad"
            if quad
            else "double"
            if double
            else "series"
            if series
            else "wide"
            if wide
            else "suffix"
        )
        and data["reference"] == (None if native else old["verified"]),
        "Changed benchmark, model or source",
    )
    if old:
        ev.check(
            data["prompts"] == old["prompts"]
            and (
                data["build"] == old["build"]
                or (
                    wide
                    and all(
                        data["build"][p]["kernel-builder"]
                        == old["build"][p]["kernel-builder"]
                        for p in old["build"]
                    )
                )
            )
            and all(
                (wide and name in ("dash_check.py", "dash_run.py"))
                or v == old["sources"][name]
                for name, v in data["sources"].items()
            )
            and data["draft_bytes"] == 581592576,
            "Changed input or execution setup",
        )
    ev.check(
        data["prompts"].keys() == spec.LIMITS.keys()
        and data["proof"].keys() == set(expected)
        and [r["method"] for r in data["runs"]] == expected,
        "Missing task or timing",
    )
    proofs = (data if native else old)["proof"]["reference"]
    for key, value in data["proof"].items():
        ev.check(
            value == proofs and value.keys() == spec.LIMITS.keys(),
            "Different raw logits or state " + key,
        )
    for task, row in proofs.items():
        item = data["prompts"][task]
        n = row["tokens"]
        limit = spec.LIMITS[task]
        ev.check(
            item["sha256"] == spec.SHA[task]
            and type(item["length"]) is int
            and 0 < item["length"] <= 2049 - limit,
            "Unexpected request",
        )
        ev.check(
            type(n) is int
            and 1 < n <= limit
            and type(row["eos"]) is bool
            and (row["eos"] or n == limit),
            "Incomplete answer",
        )
        for x in (item["ids"], row["output"], row["logits"]):
            ev.sha(x)
        ev.cache_size(row["cache"], item["length"] + n - 1)
    seen = {}
    widths = set()
    if tiles:
        captures(data["projections"])
    if attention:
        verify64(data["probe64"], expected, proofs["code"])
        linked_panels(data["projections"], mixer=mixer)
    elif panels or octet:
        panel_capture(data["projections"], octet=octet)
    for run in data["runs"]:
        mode = run["method"]
        if attention:
            linked_widths(run, mixer=mixer)
            mode = "octet"
        else:
            ev.check("attn_tiles" not in run, "Unknown attention control")
        if tiles or panels or octet:
            tile = 32 if octet or panels or mode == "tiles" else 8
            ev.check(
                run["expert_tiles"] == ([8, 32, 32, 32] if octet else [8, tile, tile])
                and all(type(k) is int for k in run["expert_tiles"]),
                "Wrong expert graphs",
            )
            # Only a change to the proposal limit may change the schedule.
            if not octet:
                mode = "quad"
        ev.check(run["samples"].keys() == spec.LIMITS.keys(), "Missing timed prompt")
        for task, row in run["samples"].items():
            gold = proofs[task]
            n = row["tokens"]
            f, l, t = (row[k + "_ns"] for k in ("first", "last", "total"))
            ev.check(
                row["output"] == gold["output"]
                and row["cache"] == (None if native else ev.fingerprint(gold["cache"]))
                and type(n) is int
                and n == gold["tokens"]
                and all(type(z) is int for z in (f, l, t))
                and 0 < f < l <= t,
                "Wrong token or clock",
            )
            events(row["events"], n, spec.LIMITS[task], mode)
            if panels or octet:
                panel_events(row, run["method"])
            if tiles or panels or octet:
                widths.update(k + 1 for _, k, _, _ in row["events"])
            if mode in ("series", "double", "quad", "panels", "octet", "attention"):
                blocks = row["series_blocks"]
                ev.check(
                    type(blocks) is int
                    and sum(e[0] >= 31 for e in row["events"])
                    <= blocks
                    <= sum(e[0] >= 15 for e in row["events"])
                    and seen.setdefault((task, mode, "series"), blocks) == blocks,
                    "Invalid decimal series count",
                )
            else:
                ev.check("series_blocks" not in row, "Unexpected series count")
            ev.check(
                seen.setdefault((task, mode), row["events"]) == row["events"],
                "Draft schedule changed",
            )
    if octet:
        ev.check(128 in widths, "Missing eight-tile verification")
    if panels or octet:
        ev.check(16 in widths, "Missing 16-row panel replay")
    if attention:
        ev.check({32, 128} <= widths, "Missing timed two- or eight-tile replay")
    elif tiles or panels or octet:
        ev.check({32, 64} <= widths, "Missing linked graph replay")
    return proofs


def table(*studies):
    buf = io.StringIO()
    out = None
    for study in studies:
        tiles = study["mode"] == "tiles"
        panels = study["mode"] == "panels"
        mixer = study["mode"] == "mixer"
        attention = study["mode"] in ATTENTION
        octet = attention or study["mode"] == "octet"
        quad = tiles or panels or octet or study["mode"] == "quad"
        double = quad or study["mode"] == "double"
        series = double or study["mode"] == "series"
        wide = series or study["mode"] == "wide"
        for method in dict.fromkeys(
            order(
                study["mode"] == "reference",
                wide=wide,
                series=series,
                double=double,
                quad=quad,
                tiles=tiles,
                panels=panels,
                octet=octet,
                attention=attention,
                mixer=mixer,
            )
        ):
            for task, limit in spec.LIMITS.items():
                rows = [
                    r["samples"][task] for r in study["runs"] if r["method"] == method
                ]
                rates = [rate(row) for row in rows]
                n = rows[0]["tokens"]
                result = {
                    "method": method,
                    "task": task,
                    "limit": limit,
                    "tokens": n,
                    "decode_median": median(rates),
                    "lo": min(rates),
                    "hi": max(rates),
                    "first_ms_median": median(r["first_ns"] for r in rows) / 1e6,
                    "wall_tok_s": len(rows)
                    * n
                    * 1e9
                    / sum(r["total_ns"] for r in rows),
                    **events(rows[0]["events"], n, limit, method),
                }
                if wide:
                    large = [e for e in rows[0]["events"] if e[0] == 15]
                    result["wide_blocks"] = len(large)
                    result["wide_matches"] = sum(e[2] for e in large)
                if series:
                    result["series_blocks"] = rows[0].get("series_blocks", 0)
                if double:
                    extra = [e for e in rows[0]["events"] if e[0] == 31]
                    result["double_blocks"] = len(extra)
                    result["double_matches"] = sum(e[2] for e in extra)
                if quad:
                    largest = [e for e in rows[0]["events"] if e[0] == 63]
                    result["quad_blocks"] = len(largest)
                    result["quad_matches"] = sum(e[2] for e in largest)
                if octet:
                    largest = [e for e in rows[0]["events"] if e[0] == 127]
                    result["octet_blocks"] = len(largest)
                    result["octet_matches"] = sum(e[2] for e in largest)
                if attention:
                    result["attn_tile"] = 32 if method in ATTENTION else 16
                if mixer:
                    result["rust_mixer"] = method == "mixer"
                if panels or octet:
                    result["expert_tile"] = 32
                    result["screen"] = 32 if method in PANELS else 8
                    result["wide_projected"] = rows[0]["wide_projected"]
                if tiles:
                    result["expert_tile"] = 32 if method == "tiles" else 8
                if out is None:
                    out = csv.DictWriter(buf, fieldnames=result, lineterminator="\n")
                    out.writeheader()
                out.writerow(result)
    return buf.getvalue()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", nargs="?", type=Path, default=OUT)
    p.add_argument("--records", type=Path, default=ev.OUT)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    extended = p.add_mutually_exclusive_group()
    extended.add_argument("--wide", action="store_true")
    extended.add_argument("--series", action="store_true")
    extended.add_argument("--double", action="store_true")
    extended.add_argument("--quad", action="store_true")
    extended.add_argument("--tiles", action="store_true")
    extended.add_argument("--panels", action="store_true")
    extended.add_argument("--octet", action="store_true")
    extended.add_argument("--attention", action="store_true")
    extended.add_argument("--mixer", action="store_true")
    a = p.parse_args()
    base = ev.read(a.records / "reference.json")
    ev.validate(base, base)
    ref, experiment = (
        ev.read(a.folder / (k + ".json")) for k in ("reference", "suffix")
    )
    audit(ref, base, None, git=a.git)
    audit(experiment, base, ref, git=a.git)
    ev.check(experiment["mode"] == "suffix", "Expected a short-suffix trial")
    mode = "summary"
    if any(getattr(a, k) for k in WIDE):
        mode = next(k for k in WIDE if getattr(a, k))
        other = ev.read(a.folder / (mode + ".json"))
        ev.check(other["mode"] == mode, "Expected " + mode + " trial")
        audit(other, base, ref, git=a.git)
        result = table(other)
    else:
        result = table(ref, experiment)
    path = a.folder / (mode + ".csv")
    if a.write:
        path.write_text(result)
    ev.check(path.read_text() == result, "Changed timings")
    print(result, end="")


if __name__ == "__main__":
    main()
