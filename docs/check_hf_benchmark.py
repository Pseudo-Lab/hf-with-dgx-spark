"""Extract a small, reproducible matrix from local kernels benchmark --json runs."""

import argparse
import hashlib
import json
import math
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/qwen4-gb10/gb10-01/hf-benchmark.json"
PATCH = ROOT / "docs/benchmark-bitwise.diff"
SOURCE = "4b197f6a199a26d4bb29253d64149bacf0e4c057"
RANKED = "123ac6da56d1150eadf28befe88b7c176f35ee2f"
TABLE = "04eeb17f4be359c1c4c5772c175f25c0a6132553"
H16 = "fa3b52ad71dda05f5f37f76f1b1ae53afa4b96a7"
MIXERS = "2e3c250fb4680d9233b063bc8e4a6d39db76c6d2"
PANELS = "42df56a96c07d2b470c61d124ec16a71e65d8735"
VECTORS = "a3f534148e7b4a35f3cd734cae123a001da64863"
ATTENTION = "303da51c1885a7b925cd4c3b08a75cafd8e96e0a"
PROJECTIONS = "ce78fa87153ca2577fe4eee8e6b8589afabf6a58"
RELEASE = "a7d7093ce2185dcc8da4c7dd11f7ed646f1f565f"
DEV = "0ff339e9ce37e9a02003ae7c2543e74c691fb80e"
HUB_FORMAT = "668d09cb75f62ddd58ee01199b2d058562ac8bd1"
REPLAY_CLI = "34d890fc3738c1c09389ac7e5efda1028fea4cb8"
REPLAY_CASES = {
    k: (REPLAY_CLI, k in ("bits", "both"), 5)
    for k in ("stock", "bits", "guard", "both")
}
HUB_CASES = {
    "stock": (HUB_FORMAT, False, 5),
    "exact": (HUB_FORMAT, True, 5),
}
CASES = {
    "stable": (RELEASE, False, 25),
    "hf-src": (RELEASE, True, 5),
    "hf-next": (DEV, True, 5),
}
PACKAGES = {
    "gb10-rmsnorm-gated": "Qwen4GB10GatedNorm.decode Qwen4GB10GatedNorm.prefill",
    "gb10-qwen4-attention": "Qwen4DecodeAttention.long Qwen4DecodeAttention.short Qwen4GroupSelection.prompt",
    "gb10-binary-draft": "DraftSearch.binary DraftSearch.mtp_q DraftSearch.w4_gate_up DraftSearch.w8_down",
    "gb10-qwen4-lowbit": "RoutedProjection.lossless RoutedProjection.rust_exponents RoutedProjection.w3 RoutedProjection.w4",
}


EXPANDED = {
    **PACKAGES,
    "gb10-qwen4-lowbit": (
        PACKAGES["gb10-qwen4-lowbit"]
        + " LinearAttention.qkv3 LinearAttention.qkv16 SharedProjection.gate3"
        + " SharedProjection.kv8 SharedProjection.index8 FirstMaximum.screen4"
    ),
}


FUSED = {
    **EXPANDED,
    "gb10-qwen4-lowbit": EXPANDED["gb10-qwen4-lowbit"]
    + " AttentionProjection.joint3 AttentionProjection.joint7 AttentionProjection.joint16"
    + " AttentionProjection.query3 AttentionProjection.output1 AttentionProjection.output8",
}


VECTORIZED = {
    **FUSED,
    "gb10-qwen4-lowbit": (
        FUSED["gb10-qwen4-lowbit"]
        + " PairedExperts.up7"
        + " PairedExperts.down7"
        + " PairedExperts.vector_up7"
        + " PairedExperts.vector_down7"
        + " LiveRows.mixed64"
        + " LiveRows.last64"
        + " AttentionProjection.vector_joint2"
        + " AttentionProjection.vector_joint7"
        + " AttentionProjection.vector_joint16"
        + " AttentionProjection.vector_query3"
        + " AttentionProjection.vector_output1"
        + " AttentionProjection.vector_output8"
    ),
}


WIDE = {
    **VECTORIZED,
    "gb10-qwen4-lowbit": VECTORIZED["gb10-qwen4-lowbit"]
    + " AttentionProjection.panel_joint17"
    + " AttentionProjection.panel_joint32"
    + " AttentionProjection.panel_query17"
    + " AttentionProjection.panel_query32"
    + " LiveRows.tile_mask64"
    + " LiveRows.tile_all128"
    + " FirstMaximum.panel16"
    + " FirstMaximum.panel32"
    + " TiledExperts.up33"
    + " TiledExperts.down33"
    + " CyclicPaths.w2"
    + " CyclicPaths.w3",
}


WITH_MIXER = {
    **WIDE,
    "gb10-qwen4-lowbit": WIDE["gb10-qwen4-lowbit"]
    + "".join(f" ResidualMixer.rows{n}" for n in (17, 32, 33, 64, 65, 128)),
}


WITH_H16 = {
    **WITH_MIXER,
    "gb10-qwen4-lowbit": WITH_MIXER["gb10-qwen4-lowbit"]
    + "".join(
        f" H16Experts.{k}"
        for k in [
            "up1",
            "down1",
            "up8",
            "down8",
            "triton_up1",
            "triton_down1",
            "triton_up8",
            "triton_down8",
        ]
    ),
}


WITH_TABLE = {
    **WITH_H16,
    "gb10-qwen4-lowbit": WITH_H16["gb10-qwen4-lowbit"]
    + "".join(f" H16Experts.table_{k}" for k in ("up1", "down1", "up8", "down8")),
}


WITH_RANKED = {
    **WITH_TABLE,
    "gb10-qwen4-attention": WITH_TABLE["gb10-qwen4-attention"]
    + "".join(
        f" Qwen4RankedAttention.{path}{width}"
        for path in ("joint", "split", "rust")
        for width in (4, 8, 16, 32)
    ),
}


def workload_records(text, dev):
    if dev:
        for line in text.splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            yield (
                r["gpu"],
                r["backend"],
                r["torch_version"],
                r["kernel_sha"],
                r["benchmark_sha"],
                r["benchmark"] + "." + r["workload"],
                r["verified"],
                r["timing_mode"],
                r["iterations"],
                r["wall_mean_ms"],
            )
    else:
        data = json.loads(text)
        m = data["machineInfo"]
        for r in data["results"]:
            t = r["timingResults"]
            yield (
                m["gpu"],
                m["backend"],
                m["pytorchVersion"],
                data["kernelCommitSha"],
                data["benchmarkScriptSha"],
                r["workload"],
                r["verified"],
                "eager",
                t["iterations"],
                t["mean_ms"],
            )


def require(ok, item):
    if not ok:
        raise ValueError(f"Unexpected benchmark record: {item}")


def replay_metadata(case, root=None, *, snapshot=False):
    import check_hf_graph_records as record

    name = case
    if snapshot:
        import check_hf_output_records as eager

        expected = eager.CLI[case]
        name += "-snap"
    else:
        expected = record.CLI_HASHES[case]
    if root is not None:
        require(
            record.file_hash(root / name / record.SOURCE) == expected, "CLI " + case
        )
    return {
        "cli_sha256": expected,
        "verify_replay": case in ("guard", "both"),
    }


def read_jsonl(text):
    from check_hf_graph_records import unique

    return [
        json.loads(line, object_pairs_hook=unique)
        for line in text.splitlines()
        if line.strip()
    ]


def extract(base, source=SOURCE, *, hub_format=False, replay=False, snapshot=False):
    runs = {}
    cases = REPLAY_CASES if replay else HUB_CASES if hub_format else CASES
    for case, (revision, patched, _) in cases.items():
        packages = {}
        for name in PACKAGES:
            rows = {}
            identity = set()
            text = (base / case / name / "timing.json").read_text()
            if replay:
                folder = base / case / name
                rows_cli = read_jsonl(text)
                require(
                    rows_cli == read_jsonl((folder / "observations.jsonl").read_text()),
                    "JSON output " + name,
                )
                require(
                    all(
                        type(x.get("warmup")) is int and x["warmup"] == 5
                        for x in rows_cli
                    ),
                    "Warmup " + name,
                )
            for (
                gpu,
                backend,
                torch,
                kernel,
                sha,
                key,
                passed,
                method,
                iters,
                ms,
            ) in workload_records(text, revision in (DEV, HUB_FORMAT, REPLAY_CLI)):
                require(key not in rows, key)
                rows[key] = {
                    "verified": passed,
                    "timing_mode": method,
                    "iterations": iters,
                    "wall_mean_ms": ms,
                }
                identity.add((gpu, backend, torch, kernel, sha))
            require(len(identity) == 1, name)
            gpu, backend, torch, kernel, sha = identity.pop()
            packages[name] = {
                "gpu": gpu,
                "backend": backend,
                "torch": torch,
                "build": kernel,
                "benchmark_sha256": sha,
                "workloads": rows,
            }
        runs[case] = {
            "cli_source": revision,
            "bitwise_patch": patched,
            "packages": packages,
            **(
                replay_metadata(case, base.parent.parent, snapshot=snapshot)
                if replay
                else {}
            ),
        }
    return {
        "source": source,
        "patch_sha256": hashlib.sha256(PATCH.read_bytes()).hexdigest(),
        "runs": runs,
    }


def verify(
    data, history, source=SOURCE, *, hub_format=False, replay=False, snapshot=False
):
    cases = REPLAY_CASES if replay else HUB_CASES if hub_format else CASES
    require(
        not snapshot or (source in (H16, TABLE, RANKED) and replay),
        "unmeasured output check",
    )
    require(
        source not in (MIXERS, H16, TABLE, RANKED) or replay,
        "mixer or H16 replay required",
    )
    require(
        not replay
        or (source in (PANELS, MIXERS, H16, TABLE, RANKED) and not hub_format),
        "replay archive",
    )
    require(
        not hub_format or source in (PROJECTIONS, ATTENTION, VECTORS, PANELS),
        "hub format source",
    )
    require(
        data["source"] == source
        and source
        in (
            SOURCE,
            PROJECTIONS,
            ATTENTION,
            VECTORS,
            PANELS,
            MIXERS,
            H16,
            TABLE,
            RANKED,
        ),
        "source",
    )
    require(
        source not in (TABLE, RANKED) or snapshot, "copy actual output for this archive"
    )
    wanted = {
        SOURCE: PACKAGES,
        PROJECTIONS: EXPANDED,
        ATTENTION: FUSED,
        VECTORS: VECTORIZED,
        PANELS: WIDE,
        MIXERS: WITH_MIXER,
        H16: WITH_H16,
        TABLE: WITH_TABLE,
        RANKED: WITH_RANKED,
    }[source]
    require(
        data["patch_sha256"] == hashlib.sha256(PATCH.read_bytes()).hexdigest(), "patch"
    )
    require(data["runs"].keys() == cases.keys(), "runs")
    total = 0
    identity = {}
    expected_device = None
    for case, (revision, patched, iterations) in cases.items():
        run = data["runs"][case]
        require(run["cli_source"] == revision and run["bitwise_patch"] is patched, case)
        if replay:
            meta = replay_metadata(case, snapshot=snapshot)
            require(
                run["verify_replay"] is meta["verify_replay"]
                and run["cli_sha256"] == meta["cli_sha256"],
                case,
            )
        require(run["packages"].keys() == wanted.keys(), case)
        for name, expected in wanted.items():
            obj = run["packages"][name]
            require("GB10" in obj["gpu"] and obj["backend"].split()[0] == "CUDA", name)
            if expected_device is None:
                expected_device = (obj["gpu"], obj["torch"])
            require((obj["gpu"], obj["torch"]) == expected_device, name)
            build = obj["build"]
            require(
                re.fullmatch("[0-9a-f]{7,40}", build) and source.startswith(build), name
            )
            sha = obj["benchmark_sha256"]
            require(re.fullmatch("[0-9a-f]{64}", sha), name)
            current = (sha, build, obj["gpu"], obj["torch"])
            require(identity.setdefault(name, current) == current, name)
            require(sorted(obj["workloads"]) == sorted(expected.split()), name)
            for key, r in obj["workloads"].items():
                require(
                    r["verified"] is True
                    and type(r["iterations"]) is int
                    and r["iterations"] == iterations,
                    key,
                )
                require(
                    r["timing_mode"] == "eager"
                    or (
                        revision in (DEV, HUB_FORMAT, REPLAY_CLI)
                        and r["timing_mode"] == "cuda_graph"
                    ),
                    key,
                )
                if source in (PANELS, MIXERS, H16, TABLE, RANKED) and (
                    replay or name == "gb10-qwen4-lowbit"
                ):
                    graph = revision in (
                        DEV,
                        HUB_FORMAT,
                        REPLAY_CLI,
                    ) and key.startswith(
                        (
                            "AttentionProjection.",
                            "FirstMaximum.",
                            "ResidualMixer.",
                            "H16Experts.",
                            "Qwen4RankedAttention.",
                        )
                    )
                    require(
                        r["timing_mode"] == ("cuda_graph" if graph else "eager"), key
                    )
                ms = r["wall_mean_ms"]
                require(type(ms) in (float, int) and math.isfinite(ms) and ms > 0, key)
                total += 1
    if history:
        for name, (sha, *_) in identity.items():
            path = f"kernels/{name}/benchmarks/benchmark.py"
            script = subprocess.check_output(
                ["git", "show", f"{source}:{path}"], cwd=ROOT
            )
            require(hashlib.sha256(script).hexdigest() == sha, path)
    return total


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--git", action="store_true")
    cli.add_argument(
        "--runs",
        type=Path,
        help="Read <case>/<package>/timing.json and check against the saved report.",
    )
    cli.add_argument(
        "--snapshot",
        action="store_true",
        help="Use the pre-reference output copy on the --h16 --replay panel.",
    )
    archive = cli.add_mutually_exclusive_group()
    archive.add_argument(
        "--replay",
        action="store_true",
        help="Check the --panels matrix for stock, bitwise, graph and joint CLI builds.",
    )
    archive.add_argument(
        "--hub-format",
        action="store_true",
        help="Check local JSON Lines from the Hub-capable CLI before and after the patch. No uploads.",
    )
    archive.add_argument(
        "--projections",
        action="store_true",
        help="Check the later run including linear attention, shared gates, KV and W4 selection.",
    )
    cli.add_argument(
        "--attention",
        action="store_true",
        help="Use the QKV+Z, query and output projection archive. May be used with --hub-format.",
    )
    cli.add_argument(
        "--vectors",
        action="store_true",
        help="Include vector layouts, paired expert projections and masked routing.",
    )
    cli.add_argument(
        "--panels",
        action="store_true",
        help="Include 32-position attention, expert tiles, W4 screening and cyclic coding.",
    )
    cli.add_argument(
        "--mixers",
        action="store_true",
        help="Include residual projections in the replay matrix.",
    )
    cli.add_argument(
        "--h16",
        action="store_true",
        help="Include W3 H16 projections using Triton and Rust.",
    )
    cli.add_argument(
        "--table",
        action="store_true",
        help="Use the later H16 archive with precomputed correlations, replay and snapshot.",
    )
    cli.add_argument(
        "--ranked",
        action="store_true",
        help="Check the ranked sparse attention crossover with CUDA Rust index dots.",
    )
    cli.add_argument("--output", type=Path)
    cli.add_argument(
        "--write",
        action="store_true",
        help="Save a new result with --runs and --output.",
    )
    args = cli.parse_args()
    if args.write and not args.runs:
        cli.error("--write requires --runs")
    if (
        sum(
            (
                args.attention,
                args.projections,
                args.vectors,
                args.panels,
                args.mixers,
                args.h16,
            )
        )
        > 1
    ):
        cli.error("Select one benchmark archive")
    if args.ranked and not args.table:
        cli.error("--ranked requires --table")
    if args.table and not (args.h16 and args.replay and args.snapshot):
        cli.error("--table requires --h16, --snapshot and --replay")
    source = (
        RANKED
        if args.ranked
        else TABLE
        if args.table
        else H16
        if args.h16
        else MIXERS
        if args.mixers
        else PANELS
        if args.panels
        else VECTORS
        if args.vectors
        else ATTENTION
        if args.attention
        else PROJECTIONS
        if args.projections or args.hub_format
        else SOURCE
    )
    if args.snapshot and not (args.h16 and args.replay):
        cli.error("--snapshot requires --h16 and --replay")
    if args.mixers and not args.replay:
        cli.error("--mixers requires --replay")
    if args.h16 and not args.replay:
        cli.error("--h16 requires --replay")
    if args.replay and not (args.panels or args.mixers or args.h16):
        cli.error("--replay requires --panels, --mixers or --h16")
    cases = REPLAY_CASES if args.replay else HUB_CASES if args.hub_format else CASES
    if args.ranked and not args.output:
        args.output = REPORT.with_name("hf-ranked.json")
    if args.table and not args.output:
        args.output = REPORT.with_name("hf-h16-table.json")
    if args.snapshot and not args.output:
        args.output = REPORT.with_name("hf-h16-snapshot.json")
    if args.h16 and not args.output:
        args.output = REPORT.with_name("hf-h16-replay.json")
    if args.mixers and not args.output:
        args.output = REPORT.with_name("hf-mixers-replay.json")
    if args.replay and not args.output:
        args.output = REPORT.with_name("hf-panels-replay.json")
    if args.panels and not args.output:
        args.output = REPORT.with_name(
            "hf-panels-hub.json" if args.hub_format else "hf-panels.json"
        )
    if args.vectors and not args.output:
        args.output = REPORT.with_name(
            "hf-vectors-hub.json" if args.hub_format else "hf-vectors.json"
        )
    if args.attention and not args.output:
        args.output = REPORT.with_name(
            "hf-attention-hub.json" if args.hub_format else "hf-attention.json"
        )
    if not args.output:
        args.output = (
            REPORT.with_name("hf-hub-format.json")
            if args.hub_format
            else REPORT.with_name("hf-projections.json")
            if args.projections
            else REPORT
        )
    data = (
        extract(
            args.runs,
            source,
            hub_format=args.hub_format,
            replay=args.replay,
            snapshot=args.snapshot,
        )
        if args.runs
        else json.loads(args.output.read_text())
    )
    count = verify(
        data,
        args.git,
        source,
        hub_format=args.hub_format,
        replay=args.replay,
        snapshot=args.snapshot,
    )
    if args.write:
        args.output.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    elif args.runs:
        require(data == json.loads(args.output.read_text()), "extracted data")
    print(
        f"Verified {count} workload records across {len(PACKAGES)} packages and {len(cases)} CLI setups"
    )


if __name__ == "__main__":
    main()
