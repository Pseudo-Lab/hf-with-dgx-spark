"""Audit public T-series weight packages, their required table and source revisions.

The optional --hub check needs only the Hub manifests and small JSON files
and model cards. Reuse the independently hashed tensor records in
biltiq/weights.json. Never load remote code or model data here.
"""

import argparse
import hashlib
import json
from pathlib import Path

import biltiq_peer
import biltiq_weights as w
import budgets
import evidence as ev
import lane_model_check as lane
import spark_widths as spark

OUT = ev.OUT.parent / "hub-trellis.json"
REPO = "Qwen/Qwen4-35B-A3B"
OLD = "c06f0c19d9411aba77f8d5948f69ae825c7161cb"
NEW = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
INDEX_SHA = "0e83dee470bca51ebfd44394ac57cd7136e3ce497660af7c47c171348242e947"
NGRAM = "mavis-ai/Qwen4-Small-NGram-Q8"
PINS = {
    "mavis-ai/Qwen4-Small-MoE-Q3T": "fa78d08ee6c6df7f368b4b568c905b2c2894474d",
    "mavis-ai/Qwen4-Small-MoE-Q4T": "2d7d11bdf0a05bc5daf60b4ab29984bcdb091f82",
    NGRAM: "815418807c405d6b2b9268037de2ef6d9bd2d116",
}
SNAPSHOT = "9149675a4bd1cb91ae083f06cec80600a63359e0c343b3d011b0c1bab5e40b1e"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def collect():
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi(token=False)

    def metadata(name, rev):
        docs = api.model_info(name, revision=rev, files_metadata=True)
        ev.check(docs.sha == rev, "Unexpected revision")
        return {
            s.rfilename: [s.size, s.lfs.sha256]
            for s in docs.siblings
            if s.rfilename.endswith(".safetensors")
        }

    def small(k):
        return Path(hf_hub_download(name, k, revision=rev, token=False)).read_bytes()

    packs = {}
    for name, rev in PINS.items():
        files = metadata(name, rev)
        table = small("qelvari-ngram-table.json")
        desc = json.loads(table)
        row = {
            "commit": rev,
            "files": files,
            "card": digest(small("README.md")),
            "binding": digest(table),
        }
        if name == NGRAM:
            actual = desc
            row.update(
                rows=actual["row_count"],
                columns=actual["row_width"],
                offset=actual["data_offset"],
            )
        else:
            recipe = small("quantization_policy.json")
            policy = json.loads(recipe)
            manifest = small("qelvari-pack.json")
            listed = json.loads(manifest)["files"]
            ev.check(
                len(listed) == len(files)
                and {i["path"]: i["bytes"] for i in listed}
                == {k: v[0] for k, v in files.items()},
                "Unlisted model file",
            )
            row.update(
                policy=digest(recipe),
                manifest=digest(manifest),
                source=policy["source_repository"],
                revision=policy["source_revision"],
                index=policy["source_index_sha256"],
                data_free=policy["data_free"],
                calibration=policy["calibration"],
                tier=policy["recipe"],
            )
            (actual,) = [x for x in desc["tables"] if x["bits"] == 8]
        row["table"] = {
            k: actual[k]
            for k in (
                "file",
                "file_bytes",
                "file_sha256",
                "bits",
                "record_stride",
                "group_size",
                "payload_sha256",
                "header_sha256",
            )
        }
        packs[name] = row
    return {
        "qwen": {
            OLD: spark.check_source(api, OLD, w.OLD_MANIFEST),
            NEW: spark.check_source(api, NEW, w.NEW_MANIFEST),
        },
        "packages": packs,
    }


def check_revisions(data):
    record = ev.read(ev.OUT.parent / "biltiq/weights.json")
    ev.check(
        ev.fingerprint(record) == biltiq_peer.WEIGHTS
        and record["shared"][w.INDEX] == INDEX_SHA
        and record["current"] == NEW
        and data["qwen"]
        == {OLD: record["prior_manifest"], NEW: record["current_manifest"]}
        and record["identical_shards"] == 30
        and len(record["changes"]) == 31
        and all(name.startswith("mtp.") for name in record["changes"])
        and sum(item["tensors"] for item in record["checks"].values()) == 1238,
        "Unexpected BF16 source revisions",
    )


def audit(data):
    check_revisions(data)
    packages = data["packages"]
    ev.check(set(packages) == set(PINS), "Missing public packs")
    table = packages[NGRAM]
    t = table["table"]
    ev.check(
        t["bits"] == 8
        and t["group_size"] == 32
        and t["record_stride"] == 144
        and table["rows"] == budgets.ROWS
        and table["columns"] == 128
        and table["offset"] == 4096
        and t["file_bytes"] == table["offset"] + table["rows"] * t["record_stride"]
        and table["files"] == {t["file"]: [t["file_bytes"], t["file_sha256"]]},
        "Unexpected shared table",
    )
    stable = None
    rows = {}
    for name, pack in packages.items():
        ev.check(
            pack["commit"] == PINS[name] and pack["table"] == t,
            "Wrong Hub revision or table binding",
        )
        ev.sha(pack["card"])
        ev.sha(pack["binding"])
        files = pack["files"]
        for size, sha in files.values():
            ev.check(type(size) is int and size > 0, "Invalid resource size")
            ev.sha(sha)
        if name == NGRAM:
            continue
        ev.sha(pack["manifest"])
        ev.sha(pack["policy"])
        ev.check(
            pack["source"] == REPO
            and pack["revision"] == OLD
            and pack["index"] == INDEX_SHA
            and pack["calibration"] is None
            and pack["data_free"] is True
            and pack["tier"] == name[-3:],
            "Unexpected source or calibration",
        )
        drafts = {k: v for k, v in files.items() if k.startswith("drafts/")}
        expert = {k: v for k, v in files.items() if k.startswith("model-experts-")}
        core = "model-core-00001-of-00001.safetensors"
        shared = {core: files[core], **drafts}
        ev.check(
            len(drafts) == 33
            and len(expert) == 8
            and len(files) == 42
            and (stable is None or stable == shared),
            "Unexpected pack layout",
        )
        stable = shared
        routed = sum(v[0] for v in expert.values())
        main = routed + files[core][0]
        total = main + t["file_bytes"]
        rows[pack["tier"]] = [
            routed,
            files[core][0],
            main,
            total,
            sum(v[0] for v in drafts.values()),
            total * 8 / budgets.PARAMETERS,
        ]
    ev.check(
        rows["Q4T"][0] - rows["Q3T"][0] == budgets.EXPERTS // 8,
        "Unexpected one-bit increment",
    )
    ev.check(ev.fingerprint(data) == SNAPSHOT, "Different Hub snapshot")
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("report", nargs="?", type=Path, default=OUT)
    p.add_argument("--hub", action="store_true")
    a = p.parse_args()
    d = ev.read(a.report)
    rows = audit(d)
    if a.hub:
        ev.check(collect() == d, "Different public weight metadata or pack description")
    for k, v in sorted(rows.items()):
        print(k, v)
    for b in (2, 3):
        n = lane.size(f"packed{b}")
        print("KREW", b + 0.5, n, 8 * n / budgets.PARAMETERS)


if __name__ == "__main__":
    main()
