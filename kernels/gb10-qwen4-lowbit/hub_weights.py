"""Audit indexed Safetensors ranges for two Qwen4 GB10 deployments, without weights."""

import argparse
import csv
import json
import math
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from urllib.request import Request, urlopen

import budgets
import evidence as ev
import footprint

OUT = ev.OUT.parent / "hub-weights.json"
INDEX = "model.safetensors.index.json"
NAMES = {
    "ChironCourseworks": "Qwen4-35B-A3B-GB10Hybrid",
    "Pilcothink": "Qwen4-35B-A3B-int4-AutoRound",
}
CHIRON, PILCO = NAMES
REVISIONS = {
    CHIRON: "deb4af6c90d38a311befb956cfd2d4e61cf19b2f",
    PILCO: "11022ce630ace85beb98fa34f954dc6aea9b3cf8",
}
DIGEST = "f38eb2a5e2bae5e9e32a1889f1c0247981fa4816ebc85fd345bd13359f90a189"
BYTES = {"BF16": 2, "F16": 2, "F32": 4, "I32": 4, "I64": 8, "U8": 1, "F8_E4M3": 1}
EXPERT = re.compile(
    r"model\.language_model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate|up|down)_proj\.(\w+)"
)
GRAM = re.compile(
    r"model\.language_model\.layers\.1\.ple\.ple_embedding\.ngram_embedding\.shard_(\d+)\.weight"
)
FIELDS = {
    CHIRON: ("input_scale", "weight", "weight_scale", "weight_scale_2"),
    PILCO: ("qweight", "qzeros", "scales"),
}


def kind(name, kind):
    if name.startswith("mtp."):
        return "draft"
    if name.startswith("model.visual."):
        return "vision"
    if name == "lm_head.weight":
        return "main"
    ev.check(name.startswith("model.language_model."), "Unexpected tensor family")
    if ".ngram_embedding." in name:
        ev.check(kind == "BF16" and GRAM.fullmatch(name), "Unexpected n-gram tensor")
        return "grams"
    if ".mlp.experts." in name:
        ev.check(EXPERT.fullmatch(name), "Unexpected expert tensor")
        return "experts"
    return "constants" if kind == "I64" else "main"


def unique(pairs):
    d = dict(pairs)
    ev.check(len(d) == len(pairs), "Duplicate key in safetensors JSON")
    return d


def inspect(raw, size):
    d = json.loads(raw, object_pairs_hook=unique)
    d.pop("__metadata__", None)
    position = 0
    for t in sorted(d.values(), key=lambda rec: rec["data_offsets"][0]):
        start, end = t["data_offsets"]
        ev.check(
            type(start) is type(end) is int
            and start == position
            and t["dtype"] in BYTES
            and type(t["shape"]) is list
            and all(type(n) is int and n > 0 for n in t["shape"])
            and (end - start) == BYTES[t["dtype"]] * math.prod(t["shape"]),
            "Tensor shape, dtype or offset mismatch",
        )
        position = end
    ev.check(position + len(raw) + 8 == size, "Mismatch between headers and shard size")
    return d


def dimensions(org, side):
    n, k = (2048, 512) if side == "down" else (512, 2048)
    if org == CHIRON:
        return {
            "input_scale": ("F32", []),
            "weight": ("U8", [n, k // 2]),
            "weight_scale": ("F8_E4M3", [n, k // 16]),
            "weight_scale_2": ("F32", []),
        }
    return {
        "qweight": ("I32", [k // 8, n]),
        "qzeros": ("I32", [k // 128, n // 8]),
        "scales": ("F16", [k // 128, n]),
    }


def audit_headers(org, info, load):
    """The remote LFS hashes are advertised identities, not hashes of downloaded bodies."""

    def read(filename):
        meta = info["files"][filename]
        raw = load(filename)
        ev.check(
            len(raw) == meta["json_bytes"]
            and sha256(raw).hexdigest() == meta["json_sha256"],
            "Source JSON changed",
        )
        return raw

    cfg = json.loads(read("config.json"), object_pairs_hook=unique)
    text = cfg["text_config"]
    ev.check(
        cfg["architectures"] == ["Qwen4MoeForConditionalGeneration"]
        and [
            text[k]
            for k in (
                "hidden_size",
                "num_hidden_layers",
                "moe_intermediate_size",
                "num_experts",
                "vocab_size",
            )
        ]
        == [2048, 40, 512, 256, 248320],
        "Unexpected model family",
    )
    q = cfg["quantization_config"]
    spec = (
        ("quant_method", "quant_algo", "producer")
        if org == CHIRON
        else (
            "quant_method",
            "bits",
            "group_size",
            "sym",
            "nsamples",
            "iters",
            "seqlen",
        )
    )
    index = json.loads(read(INDEX), object_pairs_hook=unique)
    mapping = index["weight_map"]
    shards = set(info["files"]) - {INDEX, "config.json"}
    ev.check(set(mapping.values()) == shards, "Different index file set")
    tally = defaultdict(Counter)
    experts = defaultdict(set)
    grams = set()
    for filename in sorted(shards):
        d = inspect(read(filename), info["files"][filename]["bytes"])
        ev.check(
            len(d) == info["files"][filename]["tensors"], "Unexpected tensor count"
        )
        for name, t in d.items():
            ev.check(
                mapping.pop(name, None) == filename,
                "Missing, repeated or misassigned tensor",
            )
            group = kind(name, t["dtype"])
            if org == PILCO:
                ev.check(
                    (filename == "model_extra_tensors.safetensors")
                    == (group == "draft"),
                    "Incorrect MTP location",
                )
            key = t["dtype"]
            if group == "grams":
                grams.add(int(GRAM.fullmatch(name)[1]))
            if group == "experts":
                layer, expert, side, field = EXPERT.fullmatch(name).groups()
                ev.check(
                    0 <= int(layer) < 40
                    and 0 <= int(expert) < 256
                    and dimensions(org, side).get(field) == (t["dtype"], t["shape"]),
                    "Wrong expert matrix",
                )
                experts[int(layer), int(expert), side].add(field)
                key = field + "." + key
            off = t["data_offsets"]
            tally[group][key] += off[1] - off[0]
    ev.check(
        not mapping
        and grams == set(range(128))
        and len(experts) == 30720
        and all(v == set(FIELDS[org]) for v in experts.values()),
        "Incomplete layout",
    )
    return {
        "components": {k: dict(v) for k, v in tally.items()},
        "config": {k: q[k] for k in spec},
        "metadata": index.get("metadata", {}),
    }


def metric(org, info):
    files = info["files"]
    shards = [f for k, f in files.items() if k.endswith(".safetensors")]
    ev.check(
        info["model"] == org + "/" + NAMES[org]
        and info["revision"] == REVISIONS[org]
        and len(shards) == (52 if org == CHIRON else 64)
        and len(files) == len(shards) + 2,
        "Unexpected weight source",
    )
    total = sum(f["bytes"] for f in shards)
    head = sum(8 + f["json_bytes"] for f in shards)
    sizes = {k: sum(x.values()) for k, x in info["components"].items()}
    count = sum(f["tensors"] for f in shards)
    ev.check(
        sizes.keys() == {"draft", "vision", "constants", "grams", "main", "experts"}
        and total == sum(sizes.values()) + head
        and sizes["vision"] == 2 * footprint.VISION
        and sizes["constants"] == 280
        and sizes["grams"] == 2 * budgets.PLE
        and count == (124786 if org == CHIRON else 96138),
        "Inconsistent family accounting",
    )
    if org == PILCO:
        mtp = files["model_extra_tensors.safetensors"]
        ev.check(
            info["metadata"]["total_shards"] == len(shards) - 1
            and info["metadata"]["total_size"] == total - head - sizes["draft"]
            and mtp["bytes"] - 8 - mtp["json_bytes"] == sizes["draft"],
            "Expected separate MTP weights",
        )
    text = sizes["main"] + sizes["experts"] + sizes["grams"]
    return {
        "tensors": count,
        "shards": len(shards),
        "shard_bytes": total,
        "header_bytes": head,
        "payload_bytes": sizes,
        "text_bytes": text,
        "text_bpw": text * 8 / footprint.TEXT,
        "expert_bpw": sizes["experts"] * 8 / budgets.EXPERTS,
        "without_grams": total - head - sizes["grams"],
        "no_grams_text_bpw": 8
        * (text - sizes["grams"])
        / (footprint.TEXT - budgets.PLE),
    }


def retrieve(url, f, meta):
    ev.check(
        re.fullmatch(r"model[-\w]+\.safetensors", f)
        if f not in (INDEX, "config.json")
        else True,
        "Invalid file",
    )
    count = meta["json_bytes"]
    header = f.endswith(".safetensors")
    n = count + (8 if header else 0)
    ev.check(0 < n <= 32 * 2**20, "Unreasonable header size")
    headers = {"Accept-Encoding": "identity"}
    if header:
        headers["Range"] = f"bytes=0-{n - 1}"
    with urlopen(Request(url + f, headers=headers), timeout=45) as r:
        if header:
            ev.check(
                r.status == 206
                and r.headers["Content-Range"] == f"bytes 0-{n - 1}/{meta['bytes']}",
                "Server did not return the exact header range",
            )
        else:
            ev.check(r.status == 200, "Missing metadata")
        data = r.read(n + 1)
    ev.check(len(data) == n, "Short or oversized read")
    if header:
        ev.check(int.from_bytes(data[:8], "little") == count, "Wrong header length")
        return data[8:]
    return data


def verify(info, fetch=False):
    ev.check(
        info.keys() == NAMES.keys() and ev.fingerprint(info) == DIGEST,
        "Changed header manifest",
    )
    for org, d in info.items():
        m = metric(org, d)
        ev.check(m == d["summary"], "Wrong footprint")
        if fetch:
            url = f"https://huggingface.co/{org}/{NAMES[org]}/resolve/{REVISIONS[org]}/"
            names = list(d["files"])
            with ThreadPoolExecutor(3) as pool:
                parts = pool.map(
                    lambda k, u=url, files=d["files"]: retrieve(u, k, files[k]), names
                )
                raw = dict(zip(names, parts, strict=True))
            observed = audit_headers(org, d, raw.__getitem__)
            ev.check(
                all(d[k] == v for k, v in observed.items()), "Changed header accounting"
            )
        print(org, m["shards"], m["tensors"], m["text_bpw"], m["expert_bpw"])


def compare_text(info, report, local):
    """Keep reported bpw in sync with header totals and the local model accounting."""
    paths = {}
    for org in NAMES:
        size = info[org]["summary"]
        raw = size["payload_bytes"]
        paths[org] = (size["text_bytes"], raw["experts"], raw["grams"])
    import blend_plan

    for row in csv.DictReader(local.splitlines()):
        if row["profile"] in ("microscale", "ring-mid", "channel4", "expert35"):
            paths[row["profile"]] = (
                int(row["text_bytes"]),
                int(row["expert_bytes"]),
                blend_plan.BASE["ple_bytes"],
            )
    ev.check(len(paths) == 6, "Incomplete byte comparison")
    names = [
        "Chiron GB10Hybrid",
        "Pilcothink INT4",
        "KREW P4",
        "KREW Channel4",
        "KREW expert35",
        "KREW W3",
    ]
    for name, profile in zip(
        names, (*NAMES, "microscale", "channel4", "expert35", "ring-mid"), strict=True
    ):
        text, expert, grams = paths[profile]
        core = 8 * (text - grams) / (footprint.TEXT - budgets.PLE)
        numeric = f" | {8 * expert / budgets.EXPERTS:.6f} | {expert:,} | {grams:,} | {core:.6f} | {text:,} | {8 * text / footprint.TEXT:.6f} |"
        rows = [s for s in report.splitlines() if s.startswith("| [" + name + "]")]
        ev.check(
            len(rows) == 1 and rows[0].replace("¹", "").endswith(numeric),
            "Changed text denominator for " + name,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--fetch",
        action="store_true",
        help="Recheck public model indexes, configs and header ranges online",
    )
    args = p.parse_args()
    data = ev.read(OUT)
    verify(data, args.fetch)
    compare_text(
        data,
        (OUT.parent.parent / "hub-weights.md").read_text(),
        OUT.with_name("budget-paths.csv").read_text(),
    )
