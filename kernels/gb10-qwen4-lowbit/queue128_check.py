"""Stress the W3 graph at 128 slots on the full 65,536-token workload."""

import argparse
import json
from pathlib import Path
from statistics import median

import evidence as ev
import gpuwerk32_check as wide
import int8_panel_check as grid
import packed_queue_check as queue
import queue32_check as prior
import retrieval_check
import search_check
import w3_routes_check as ab

OUT = prior.OUT.parent / "queue128"
SOURCES = prior.SOURCES | {
    "int8_panel_check.py",
    "logit_stream.py",
    "queue128_run.py",
    "queue128_check.py",
}
N = 128
TOTAL = 65536
TILED = OUT.parent / "tile128"
FUSION = OUT.parent / "wave128"
GROUPED = OUT.parent / "grouped128"
INTERLEAVED = OUT.parent / "interleaved128"
STRIPED = OUT.parent / "striped128"
QUAD = OUT.parent / "quad128"
JOINED = OUT.parent / "joined128"
PANELS = {**queue.PANELS, "compact_jobs": True}


def options(p):
    prior.options(p)
    p.add_argument("--queue32", type=Path, default=prior.OUT)


def vector_profiles():
    return {
        key: {
            "panels": "both",
            "state": "p8w16",
            "vector_tiles": key == ab.TUNED,
            "rust_vocab32": True,
        }
        for key in (ab.BASE, ab.TUNED)
    }


def wave_profiles():
    profile = vector_profiles()[ab.TUNED]
    return {ab.BASE: dict(profile, wave="base"), ab.TUNED: dict(profile, wave="fused")}


def grouped_profiles():
    profile = wave_profiles()[ab.TUNED]
    return {
        ab.BASE: dict(profile, grouped=False),
        ab.TUNED: dict(profile, grouped=True),
    }


def interleaved_profiles():
    profile = grouped_profiles()[ab.TUNED]
    return {
        key: dict(profile, interleaved=key == ab.TUNED) for key in (ab.BASE, ab.TUNED)
    }


def striped_profiles():
    profile = interleaved_profiles()[ab.TUNED]
    return {
        key: dict(
            profile,
            striped=key == ab.TUNED,
            state="p8w4" if key == ab.TUNED else "p8w16",
        )
        for key in (ab.BASE, ab.TUNED)
    }


def quad_profiles():
    source = striped_profiles()[ab.BASE]
    return {key: dict(source, quad=key == ab.TUNED) for key in (ab.BASE, ab.TUNED)}


def joined_profiles():
    # A new head-to-head run. Both use the same W3 cache, full vocabulary
    # and W3 vector tiles. Neither arm depends on a performance ranking.
    return {
        ab.BASE: dict(vector_profiles()[ab.TUNED], join=None),
        ab.TUNED: dict(interleaved_profiles()[ab.TUNED], join=16),
    }


def sources(profiles):
    if "join" in profiles[ab.BASE]:
        import prefill_join_check

        return SOURCES | prefill_join_check.SOURCES | {"generate.py"}
    return SOURCES


def prompt_group(profiles):
    if "join" in profiles[ab.BASE]:
        return {key: v["join"] or queue.GROUP for key, v in profiles.items()}
    return queue.GROUP


def panel_launches(shared, quad=False):
    grids = []
    for i in range(40):
        indexed = i % 4 == 3
        if quad:
            grids.extend(
                [
                    ["panel_i8_query_2048_128", 2048, 1, 128, 6]
                    if indexed
                    else ["panel_i8_quad_2048_128", 6144, 1, 32, 6],
                    ["panel_i8_quad_4096_128", 512, 1, 128, 6],
                ]
            )
        elif shared:
            grids.extend(
                [
                    [
                        "panel_i8_mixed_2048_128",
                        4096 if indexed else 3072,
                        1,
                        64 if indexed else 128,
                        6,
                    ],
                    ["panel_i8_mixed_4096_128", 512, 1, 128, 6],
                ]
            )
        else:
            grids.extend(
                [
                    ["panel_i8_mixed_2048_32", 1024 if indexed else 1536, 1, 64, 6],
                    ["panel_i8_mixed_4096_32", 512, 1, 32, 6],
                ]
                * 4
            )
    return grids


def variants(p):
    group = p.add_mutually_exclusive_group()
    group.add_argument("--vector-tiles", action="store_true")
    group.add_argument("--wide-fusion", action="store_true")
    group.add_argument("--grouped-wave", action="store_true")
    group.add_argument("--interleaved-wave", action="store_true")
    group.add_argument("--striped-wave", action="store_true")
    group.add_argument("--quad-wave", action="store_true")
    group.add_argument("--joined-wave", action="store_true")


def inputs(a):
    source = prior.inputs(a)
    control = ev.read(a.queue32 / "result.json")
    prior.audit(control, source, a.git)
    # Apply the same operators at 128 regardless of their measured C32 speed.
    # This isolates a batch-size interaction without retuning on the comparison.
    refs, original, _, profiles = source
    rows = [row for trial in original["runs"] for row in trial["serial"]]
    ev.check(
        len(rows) == N and all(r["tokens"] == wide.LIMIT for r in rows),
        "Expected two complete 64-request waves",
    )
    if getattr(a, "joined_wave", False):
        profiles = joined_profiles()
    elif getattr(a, "quad_wave", False):
        profiles = quad_profiles()
    elif getattr(a, "striped_wave", False):
        profiles = striped_profiles()
    elif getattr(a, "interleaved_wave", False):
        profiles = interleaved_profiles()
    elif getattr(a, "grouped_wave", False):
        profiles = grouped_profiles()
    elif getattr(a, "wide_fusion", False):
        profiles = wave_profiles()
    elif getattr(a, "vector_tiles", False):
        profiles = vector_profiles()
    return refs, original, control, profiles, rows


def calls(profile):
    experts, paired = prior.kernels(profile)
    jobs = grid.graph_calls(N, "compact", wide.PROFILE, mixer=True)
    if profile.get("vector_tiles", False):
        jobs = [n.replace("w3_tiles_", "w3_vector_tiles_") for n in jobs]
    elif experts["up"] == "p8":
        jobs = [n.replace("w3_tiles_", "w3_planar_tiles_") for n in jobs]
    if profile.get("interleaved"):
        merged = []
        at = 0
        while at < len(jobs):
            if "panel_i8_" in jobs[at]:
                pair = jobs[at : at + 2]
                ev.check(jobs[at : at + 8] == pair * 4, "Expected four complete panels")
                merged.extend([name.removesuffix("_32") + "_128" for name in pair])
                at += 8
            else:
                merged.append(jobs[at])
                at += 1
        jobs = merged
    jobs = prior.state.panels.names(jobs, paired, mixed=profile.get("wave") == "fused")
    if profile.get("quad"):
        changed = {
            "panel_i8_mixed_2048_128": "panel_i8_query_2048_128",
            "z_panel_i8_mixed_2048_128": "z_panel_i8_quad_2048_128",
            "panel_i8_mixed_4096_128": "panel_i8_quad_4096_128",
        }
        return [changed.get(name, name) for name in jobs]
    return jobs


def expert_grid(profile):
    if profile.get("vector_tiles", False):
        return [
            ["w3_vector_tiles_up", 16, 280, 128],
            ["w3_vector_tiles_down", 32, 280, 128],
        ] * 40
    return [
        [name, x, 280, threads]
        for name, x, _, threads in prior.tile.launches(prior.kernels(profile)[0])
    ]


def matrix(profile):
    if profile["state"] is None:
        return {}, 0
    if profile["state"] == "p8w4":
        ev.check(profile.get("striped") is True, "Expected four state stripes")
        return {"batch_delta4_e8": 480}, 4 + N * 30 * 7 * 32 * 260 * 4
    if profile["state"] == "p8w16":
        symbol = "batch_delta16_e8" if profile.get("grouped") else "batch_delta16_l8"
        return {symbol: 480}, 4 + N * 30 * 7 * 32 * 260 * 4
    _, warps = prior.state.sweep.PARAMS[profile["state"]]
    return {f"batch_delta{warps}": 480}, 4 + N * 30 * 3 * 32 * 260 * 4


def attention(v, grouped):
    n = 32 if grouped else 8
    ev.check(
        v["qsa_slots"] == [[i, j, n] for i in range(3, 40, 4) for j in range(0, N, n)],
        "Wrong QSA order or slot range",
    )
    ev.check(
        v["value_grid"] == ([["group_value", 4, 32, 2, 64, 6]] * 40 if grouped else []),
        "Unexpected QSA grid",
    )


def arm(v, profile):
    if "join" in profile:
        ev.check(
            profile in joined_profiles().values()
            and (profile["join"] is None or type(profile["join"]) is int),
            "Wrong combined wave",
        )
        profile = {k: v for k, v in profile.items() if k != "join"}
    active = profile
    if "quad" in profile:
        ev.check(
            type(profile["quad"]) is bool and profile in quad_profiles().values(),
            "Invalid four-channel projection",
        )
        profile = {k: v for k, v in profile.items() if k != "quad"}
    if "striped" in profile:
        striped = profile["striped"]
        op = "batch_delta4_e8" if striped else "batch_delta16_e8"
        ev.check(
            type(striped) is bool
            and profile in striped_profiles().values()
            and v["state_blocks"]
            == [[op, 128 if striped else 32, 8, 1, 128 if striped else 512, 9]] * 480,
            "Unexpected DeltaNet stripes or grid",
        )
    if profile.get("wave") is not None:
        if "interleaved" in profile:
            ev.check(
                type(profile["interleaved"]) is bool
                and profile.get("grouped") is True
                and profile
                in (
                    striped_profiles()
                    if "striped" in profile
                    else interleaved_profiles()
                ).values()
                and v["panels"]
                == panel_launches(profile["interleaved"], active.get("quad", False)),
                "Invalid interleaved projection, grid or policy",
            )
            attention(v, True)
        elif "grouped" in profile:
            ev.check(
                type(profile["grouped"]) is bool
                and profile in grouped_profiles().values(),
                "Changed grouped profile",
            )
            attention(v, profile["grouped"])
        else:
            ev.check(profile in wave_profiles().values(), "Changed wide profile")
        emit = ["residual_decode", 512, 1, 128, 6]
        # After the first attention is exactly one residual, then a lexical
        # update before the other 39 layers each emit two fused updates.
        grid = [
            emit,
            ["ple_independent_ids", 128, 1, 16, 6],
            ["ple_independent_filter", 4096, 1, 256, 7],
        ] + [emit] * 78
        ev.check(
            v["group_grid"] == (grid if profile["wave"] == "fused" else []),
            "Incorrect PLE and RMSNorm order",
        )
    counts, total = matrix(profile)
    if profile.get("rust_vocab32"):
        gather = (
            ["gather_tile_vectors", 1024, 1, 32, 4]
            if profile["vector_tiles"]
            else ["gather_tiles", 1024, 1, 32, 2]
        )
        ev.check(
            v["gather_grid"] == [gather] * 40
            and v["vocab_grid"] == [["vocab4_d32", 320, 97, 32, 6]] * 4,
            "Wrong route or vocabulary groups",
        )
    ev.check(
        v["calls"] == calls(active)
        and v["expert_grid"] == expert_grid(profile)
        and v["delta_grid"] == counts
        and v["extra_bytes"] == total
        and v["state"] == profile["state"]
        and prior.state.sweep.valid(v["setup_ns"]),
        "Wrong kernel, cache, or control",
    )


def proof(v, rows, profile=None):
    head_count = v["heads"]
    if profile is not None and "join" in profile:
        import prefill_join_check as prefill

        expected = prefill.expected("base8" if profile["join"] is None else "cut16")
        ev.check(
            v["prompts"] == expected
            and all(type(t) is int for t in v["prompts"].values())
            and head_count == expected["shared_prompt_head"],
            "Expected complete 128-request prompt sharing",
        )
    else:
        ev.check(
            type(head_count) is int and head_count >= 16,
            "Missing ordinary shared heads",
        )
    ev.check(
        v["results"] == rows
        and v["schedule"] == [[j, 0, 511] for j in range(N)]
        and type(v["heads"]) is int
        and v["plans"] == 40 * v["heads"]
        and v["stored_logits"] == 0,
        "Missing or different full vocabulary, cache or slot",
    )


def timings(trials, rows):
    for tag, row in zip(ab.ORDER, trials, strict=True):
        ev.check(tag == row["layout"] and len(row["waves"]) == 1, "Expected ABBA")
        ab.local.times(row["waves"][0], rows)
    result = ab.summary(trials, TOTAL)
    for tag in (ab.BASE, ab.TUNED):
        runs = [r["waves"][0] for r in trials if r["layout"] == tag]
        first = [r["events"][0]["first_ns"] for r in runs]
        duration = sum(r["ns"] for r in runs) - sum(first)
        ev.check(duration > 0, "Missing decode span")
        result[tag].update(
            first_s=median(first) / 1e9,
            decode_tps=2 * (TOTAL - N) * 1e9 / duration,
            rates=[TOTAL * 1e9 / r["ns"] for r in runs],
        )
    return result


def audit(d, source, git):
    refs, original, control, profiles, rows = source
    retrieval_check.provenance(
        d, refs[0], sources(profiles), git, builds=search_check.BUILDS
    )
    ev.check(
        d["status"] == [original["verified"], control["verified"]]
        and d["profiles"] == profiles
        and d["cache"] == refs[3]
        and d["settings"] == ab.local.settings(wide.PROFILE)
        and d["traces"] == ev.fingerprint(refs[1]["traces"])
        and len({z["kernel"]["commit"] for z in d["build"].values()}) == 1
        and prior.state.sweep.valid(d["peak"])
        and d["peak"] >= original["prefill_bytes"]
        and d["width"] == N
        and d["group"] == prompt_group(profiles)
        and d["panels"] == PANELS
        and d["limit"] == wide.LIMIT
        and set(d["arms"]) == set(ab.ORDER),
        "Wrong capture, sources or settings",
    )
    for tag, v in d["arms"].items():
        arm(v, profiles[tag])
        proof(v["proof"], rows, profiles[tag])
    summary = timings(d["runs"], rows)
    summary.update(profiles=profiles, peak=d["peak"], hash_bytes=TOTAL * ev.V * 4)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    options(p)
    p.add_argument("folder", nargs="?", type=Path)
    variants(p)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    if a.folder is None:
        a.folder = (
            JOINED
            if a.joined_wave
            else QUAD
            if a.quad_wave
            else STRIPED
            if a.striped_wave
            else INTERLEAVED
            if a.interleaved_wave
            else GROUPED
            if a.grouped_wave
            else FUSION
            if a.wide_fusion
            else TILED
            if a.vector_tiles
            else OUT
        )
    result = audit(ev.read(a.folder / "result.json"), inputs(a), a.git)
    path = a.folder / "summary.json"
    if a.write:
        path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    ev.check(result == ev.read(path), "Stale large-wave summary")
    print(result)


if __name__ == "__main__":
    main()
