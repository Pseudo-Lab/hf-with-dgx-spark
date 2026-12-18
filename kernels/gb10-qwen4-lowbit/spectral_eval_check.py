"""Audit the weight-only projection budget, greedy outputs, task pairs and timings."""

import argparse
import json
from pathlib import Path

import answer_time
import blend_check as blend
import blend_paired as joint
import blend_plan
import evidence as ev
import final_summary
import paired
import spectral_check as spec
import spectral_profiles as profiles
import w3_compare

OUT = spec.OUT
SOURCES = (
    blend.SOURCES
    | spec.SOURCES
    | {
        "spectral_profiles.py",
        "spectral_eval_run.py",
        "spectral_eval_check.py",
    }
)
PROFILES = tuple(profiles.PROFILES)


def control(a):
    refs = blend.references(a.inputs, a.git)
    channel = spec.original(a.inputs / "channel4/weights.json")
    blend.weights(channel, refs, git=a.git)
    data = ev.read(a.folder / "weights.json")
    plans = spec.audit(data, channel, a.git)
    aliases = profiles.aliases(plans, channel["plans"]["channel4"]["mask"])
    weights = {
        "verified": data["verified"],
        "non_expert": channel["non_expert"],
        "plans": {},
    }
    for profile, k in profiles.PROFILES.items():
        mask = plans[k]["mask"]
        ev.check(
            profiles.layout(data, profile) == blend_plan.widths(mask),
            "Different inference recipe",
        )
        weights["plans"][profile] = {"mask": mask, **blend_plan.footprint(mask)}
    return refs, weights, channel, aliases


def selection(a):
    _, _, _, aliases = control(a)
    return [name for name, target in aliases.items() if name == target]


def source(a, refs, payload, name, *, sources=SOURCES):
    fresh = name != "channel4"
    folder = a.folder / name if fresh else a.inputs / "channel4/channel4"
    t, c, d = (
        ev.read(folder / (step + ".json")) for step in ("target", "classic", "answers")
    )
    opts = {"sources": sources if fresh else blend.SOURCES, "git": a.git}
    blend.target(t, refs, payload, name, **opts)
    wiki = blend.classic(c, refs, payload, t, name, **opts)
    speed = blend.answers(d, refs, payload, t, c, name, **opts)
    ev.check(t["build"] == c["build"] == d["build"], "Mixed model builds")
    if fresh and a.regrade:
        final_summary.regrade(*a.regrade, d)
    return t, c, d, wiki, speed


def comparisons(series, wiki, *, repeats=paired.REPEATS):
    # The English/Korean translations stay in a single resampling unit.
    pairs = (
        ("reference", "attn-proj"),
        ("variance4", "spectral4"),
        ("channel4", "spectral4"),
        ("channel4", "variance4"),
        ("attn-proj", "spectral4"),
        ("attn-proj", "variance4"),
    )
    expected = {"reference", "attn-proj", "channel4", *PROFILES}
    return assess(series, wiki, expected, pairs, repeats)


def assess(series, wiki, expected, pairs, repeats=paired.REPEATS):
    ev.check(
        set(series) == expected and set(wiki) == expected - {"reference"},
        "Missing response series",
    )
    result = w3_compare.assess(
        series, repeats, names={k: k for k in sorted(expected)}, pairs=pairs
    )
    for row in result["pairs"][1:]:
        x, y = row["before"], row["after"]
        row["tasks"] = joint.breakdown(series[x][0], series[y][0])
        row["wiki"] = joint.corpus(wiki[x], wiki[y])
        for key, total in (
            ("same_output", "matches"),
            ("gained", "gained"),
            ("lost", "lost"),
        ):
            ev.check(
                sum(row["tasks"][t][key] for t in ("kmmlu", "ko", "en")) == row[total],
                "Changed paired grades",
            )
    return result


def report(a):
    refs, weights, channel, aliases = control(a)
    root = a.inputs / ("lowbit" if (a.inputs / "lowbit").is_dir() else "raw")
    series = blend.peer.reference_times(refs["original"], root, a.inputs, a.git)
    wiki = {"attn-proj": refs["ref"]["wiki"]}
    machines = {}
    artifacts = {}
    for k in ("channel4", *PROFILES):
        actual = aliases.get(k, k)
        if actual not in artifacts:
            artifacts[k] = source(a, refs, channel if k == "channel4" else weights, k)
        t, c, d, stats, speed = artifacts[actual]
        payload = channel if k == "channel4" else weights
        ev.check(
            t["model_bytes"] + t["tables"] == payload["plans"][k]["resident_bytes"],
            "Wrong total byte cost",
        )
        series[k] = d["results"], d["timed"]
        wiki[k] = c["wiki"]
        machines[k] = {
            "measured_as": actual,
            "wiki": stats,
            "speed": speed,
            "cache": t["cache"],
            "resident_bytes": t["model_bytes"] + t["tables"],
            "file_bytes": t["file_bytes"],
            "convert_s": t["convert_s"],
            "compared_with_original": blend.micro.outcomes(refs["original"], d),
        }
    if len(artifacts) > 2:
        a1, a2 = [artifacts[k][0] for k in PROFILES]
        ev.check(
            a1["build"] == a2["build"] and a1["cache"] != a2["cache"],
            "Expected distinct layouts on one build",
        )
    samples = {}
    for name, (rows, times) in series.items():
        answer_time.response.match(times, rows)
        samples[name] = rows, [t["total_ns"] / 1e6 for t in times]
    return {"models": machines, "paired": comparisons(samples, wiki)}


def args(p):
    p.add_argument("folder", type=Path, nargs="?", default=OUT)
    p.add_argument("--inputs", type=Path, default=OUT.parent)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    args(p)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    p.add_argument("--list", action="store_true")
    p.add_argument("--regrade", nargs=2, type=Path)
    a = p.parse_args()
    if a.list:
        print(*selection(a))
        return
    result = report(a)
    raw = json.dumps(result, indent=2, allow_nan=False, sort_keys=True) + "\n"
    out = a.folder / "evaluation.json"
    if a.write:
        out.write_text(raw)
    ev.check(out.read_text() == raw, "Stale spectral results")
    for k, v in result["models"].items():
        print(k, v["measured_as"], v["resident_bytes"])


if __name__ == "__main__":
    main()
