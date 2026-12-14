"""Verify immutable veloGB10 comparison inputs and count stored target bytes.

Use --stage to fetch only named files into the normal Hugging Face cache
and hard-link them into a private directory on the same file system. Read
the latter through read-only mounts. A run without --stage never downloads.
"""

import argparse
import hashlib
import json
import os
from collections import Counter
from pathlib import Path

import budgets
import evidence as ev
import footprint
import nv_payload
import velo_probe as probe

MANIFEST = ev.HERE / "fixtures/velo.json"
OUTPUT = ev.OUT.parent / "velo-sizes.json"
DRAFT = "DotH-DWarp-v2"
REVISIONS = {**probe.REVISION, DRAFT: "b6ad31de02739d8923f8011900e7b1da6cf83258"}


def verify(path, entry):
    n, digest = entry
    ev.check(path.is_file() and path.stat().st_size == n, "Unexpected file size")
    if len(digest) == 40:
        ev.check(n < 64_000_000, "Unexpected Git blob size")
        computed = hashlib.sha1(f"blob {n}\0".encode() + path.read_bytes()).hexdigest()
    else:
        computed = probe.sha(path)
    ev.check(computed == digest, f"Content mismatch for {path.name}")


def validate(label, record):
    ev.check(record["revision"] == REVISIONS[label], "Wrong checkpoint revision")
    for name in record["files"]:
        path = Path(name)
        ev.check(
            not path.is_absolute()
            and not name.startswith(".")
            and ".." not in path.parts
            and name.endswith(
                (".json", ".txt", ".model", ".jinja", ".tffp5", ".bin", ".safetensors")
            ),
            "Unexpected checkpoint component",
        )


def prepare(folder, label, record, *, stage):
    validate(label, record)
    folder = folder / label
    if stage:
        from huggingface_hub import hf_hub_download
    for key, entry in record["files"].items():
        path = folder / key
        if stage and not path.exists():
            src = Path(
                hf_hub_download(
                    record["repo"], key, revision=record["revision"], token=False
                )
            )
            path.parent.mkdir(parents=True, exist_ok=True)
            os.link(src.resolve(strict=True), path)
        ev.check(not path.is_symlink(), "Use real files or hard links under the mount")
        verify(path, entry)
    actual = {
        str(path.relative_to(folder)) for path in folder.rglob("*") if path.is_file()
    }
    ev.check(actual == record["files"].keys(), "Unexpected mounted files")


def scan(folder, manifest):
    layouts = {}
    for label, record in manifest.items():
        amounts = Counter()
        draft = label.startswith(DRAFT)
        for name in record["files"]:
            if name.endswith(".safetensors"):
                amounts.update(
                    nv_payload.spans(
                        folder / label / name, "draft" if draft else "target"
                    )
                )
        entry = {"tensors": dict(sorted(amounts.items()))}
        if label.startswith("VeloQ1-"):
            m = ev.read(folder / label / "quant_manifest.json")
            ev.check(
                [t["layer"] for t in m["layers"]] == list(range(41)),
                "Layer order or MTP missing",
            )
            entry.update(
                achieved_bpw=m["achieved_bpw"],
                layer_bpw=[x["moe_avg_bpw"] for x in m["layers"]],
            )
        layouts[label] = entry
    return layouts


def aggregate(layouts, manifest):
    ev.check(layouts.keys() == manifest.keys() == REVISIONS.keys(), "Missing inventory")
    stats = {}
    for label, rec in manifest.items():
        validate(label, rec)
        index = rec["files"]

        def count(names, index=index):
            return sum(index[name][0] for name in names)

        weights = [k for k in index if k.endswith(".safetensors")]
        values = layouts[label]["tensors"]
        ev.check(
            all(type(x) is int and x > 0 for x in values.values())
            and count(weights) > sum(values.values()),
            "Tensor accounting",
        )
        row = {"mount_bytes": count(index), "tensor_bytes": sum(values.values())}
        stats[label] = row
        if label.startswith(DRAFT):
            ev.check(all(k.startswith("draft/") for k in values), "Draft")
            continue
        ev.check(
            index["tokenizer-compat/tokenizer.json"]
            == manifest["original"]["files"]["tokenizer-compat/tokenizer.json"],
            "Tokenizer changed",
        )
        dense = (footprint.TEXT - budgets.EXPERTS - budgets.PLE) * 2
        expected = {
            "other/BF16": dense,
            "buffers/I64": 280,
            "vision/BF16": footprint.VISION * 2,
        }
        tables = 0
        if label == "original":
            expert = budgets.EXPERTS * 2
            ple = budgets.PLE * 2
            expected.update(
                {"mtp/BF16": 1717249536, "experts/BF16": expert, "ple/BF16": ple}
            )
            mtp = 0
        else:
            expected["mtp/BF16"] = 106636800
            paths = [f"moe_L{i:02d}.tffp5" for i in range(40)]
            ev.check(
                {k for k in index if k.endswith(".tffp5")} == {*paths, "moe_mtp.tffp5"},
                "Missing expert layers",
            )
            expert = count(paths)
            ple = count(["ple_ngram_nvfp4.bin"])
            tables = count(["pw_v5_tables.bin"])
            mtp = count(["moe_mtp.tffp5"])
            bits = layouts[label]["layer_bpw"]
            ev.check(
                len(bits) == 41 and all(ev.finite(b) and 0 < b < 16 for b in bits),
                "Invalid layer estimates",
            )
            reported = layouts[label]["achieved_bpw"]
            ev.check(ev.finite(reported) and 0 < reported < 16, "Invalid reported bits")
            ev.check(
                abs(sum(bits) / len(bits) - reported) < 1.0e-6,
                "Manifest average mismatch",
            )
            row["reported_41_layer_bpw"] = reported
            row["reported_target_expert_bpw"] = sum(bits[:40]) / 40
        if label == "VeloQ1-2.26bpw":
            # This pack converts some of the remaining dense projections to NVFP4.
            for part, fp4_bytes, scale_bytes in (
                ("other", 345_374_720, 584),
                ("mtp", 9_961_472, 16),
            ):
                expected[part + "/BF16"] -= 4 * fp4_bytes
                expected[part + "/U8"] = fp4_bytes
                expected[part + "/F8_E4M3"] = fp4_bytes // 8
                expected[part + "/F32"] = scale_bytes
        ev.check(values == expected, "Unexpected backbone")
        dense = sum(b for k, b in values.items() if k.startswith("other/"))
        draft_bytes = sum(b for k, b in values.items() if k.startswith("mtp/"))
        text = dense + expert + ple + tables
        row.update(
            expert_bytes=expert,
            ple_bytes=ple,
            other_bytes=dense,
            tables=tables,
            mtp_bytes=mtp + draft_bytes,
            text_bytes=text,
            text_bpw=text * 8 / footprint.TEXT,
            stored_expert_bpw=expert * 8 / budgets.EXPERTS,
        )
    return stats


def main(args):
    manifest = ev.read(MANIFEST)
    if args.stage or args.mounts:
        ev.check(args.mounts is not None, "Supply private directory")
        for name in args.stage or manifest:
            prepare(args.mounts, name, manifest[name], stage=bool(args.stage))
            print("Verified", name, flush=True)
        if args.stage:
            return
        layouts = scan(args.mounts, manifest)
    else:
        layouts = ev.read(args.path)["layouts"]
    record = {
        "manifest_sha256": probe.sha(MANIFEST),
        "layouts": layouts,
        "sizes": aggregate(layouts, manifest),
    }
    if args.write:
        ev.check(args.mounts, "A new inventory must verify the source files")
        args.path.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    ev.check(ev.read(args.path) == record, "Inventory changed")
    for name, x in record["sizes"].items():
        print(
            name,
            x["mount_bytes"],
            round(x.get("text_bpw", 0), 6),
            round(x.get("stored_expert_bpw", 0), 6),
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--path", type=Path, default=OUTPUT)
    cli.add_argument("--mounts", type=Path)
    cli.add_argument("--stage", nargs="+", choices=REVISIONS)
    cli.add_argument("--write", action="store_true")
    cfg = cli.parse_args()
    if cfg.stage:
        os.umask(0o077)
    main(cfg)
