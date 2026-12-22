"""Check published Pentatonic inputs, the GB10 table and NVFP4 byte counts.

Pass a checkout via --recipe. --online only requests small metadata files and
the five safetensors headers, never weights. The default is entirely offline.
No code or tokenizer from the external recipe is executed.
"""

import argparse
import ast
import collections
import hashlib
import json
import math
import struct
from pathlib import Path
from urllib.request import Request, urlopen

COMMIT = "f482bcbaa4a5a81df71f171e292374e632809623"
ENGINE = "1ce28b9630b8a76c5a218bcc0b10d3fe15d7537e"
HUB = "PentatonicLabs/Qwen4-35B-A3B-NVFP4"
REVISION = "4bc7d0cc36c59f5ba7b87fa2dcd304d66ddb5a53"
FILES = {
    "bench/common.py": "7fc807487aec6d56ea40e9223f64d4706785914505e9772a52e6e2a13a487f04",
    "bench/decode.py": "023dd917c54f5fb7562a572dcc808d8ddef59378102759c0cfa193ee3b7658cf",
    "bench/prefill.py": "3fa698086d3cd1cf70f84b63c23e187da7fdcaf2a9a440a0418a7fc019cede08",
    "RESULTS.md": "1cea027cd0dde606b02f4484014427bc17c5aa3a748279e781537b0e71c03cb1",
    "serve.sh": "836a1abade68cd7e60e289cf08e6859239150e7f05935493a56047d38ad8b9ae",
}
META = {
    "SHA256SUMS": "9840300414dd3271d7bafbba53181ce3191293cf8fa4f920c61566545ff6a63a",
    "model.safetensors.index.json": "e8d313bda45af40987c5953aec797ffea0ee7030fb97b1f6a40bc3678e35db04",
    "export/export_nvfp4.py": "0c73d1bd51a2d02e71eb14a3d75a85e95df448d718f362ecf50bef04ec334aaa",
    "config.json": "99e03fafcb94612479f2f03f5f9542589b67ea24c33d47c66a70741d7a269fd1",
}
SHARDS = [
    {
        "name": "model-00001-of-00005.safetensors",
        "bytes": 8585152520,
        "sha": "4252ce3fb3f1f5012b510609c22355bc8514c2a9bbf535464d4cce820aece621",
        "hs": 658448,
        "hsh": "c1546a707105d632c77698b64bd64f4142bc05641879981d70b8a665f1a3e786",
    },
    {
        "name": "model-00002-of-00005.safetensors",
        "bytes": 8591385728,
        "sha": "34ebd8c16dbcf8c598461a328a7f911da5f0886c3c44457f030fda5aa2edc163",
        "hs": 1629256,
        "hsh": "7635a42a5cbe094b2e3af0ac590b0683816744105cd8f4082f75ba04491bc7ba",
    },
    {
        "name": "model-00003-of-00005.safetensors",
        "bytes": 8593832404,
        "sha": "51f7bf89578f667f36c9a692b17befa01894941e03f524a4c087a1753b528907",
        "hs": 5459944,
        "hsh": "00ae26188349fee2ed1f0af35e926de00ce77eb2987190ab05750a6c24864544",
    },
    {
        "name": "model-00004-of-00005.safetensors",
        "bytes": 8592666928,
        "sha": "ae26e99ed8a1ec93998fc65a5e570a3f8be5d4bca7e8def314bdad40fe5553dc",
        "hs": 5159632,
        "hsh": "9a40905cfbd10bbb2fe8469d17b9d7c9bcad831e16257708feff3a727790ff65",
    },
    {
        "name": "model-00005-of-00005.safetensors",
        "bytes": 1015719520,
        "sha": "042391ce001f41adb316eb708b4cdd931e8dea24f9ff12db74a7cefea464aa49",
        "hs": 293088,
        "hsh": "1a1a24cb7af5a1056256bcc4f74824d4abc525792b698051033482455915343e",
    },
]
TEXT = 55_518_065_792
PAYLOAD = {
    "other/I64/w": 280,
    "experts/F32/scale": 122880,
    "lm_head/BF16/w": 1017118720,
    "other/BF16/w": 1789323520,
    "other/F8_E4M3/w": 1422131200,
    "experts/F8_E4M3/scale": 2013265920,
    "table/F8_E4M3/scale": 1280028672,
    "other/U8/scale": 44441600,
    "experts/U8/w": 16106127360,
    "table/U8/w": 10240229376,
    "table/F32/scale": 4,
    "visual/BF16/w": 893142496,
    "mtp/F32/scale": 3072,
    "mtp/BF16/w": 106636800,
    "mtp/F8_E4M3/scale": 50331648,
    "mtp/U8/w": 402653184,
}
KINDS = ("code", "prose")
PREFIX = {"code": 29, "prose": 16}
TEXT_SHA = {
    "code": "cb47cc561eccc97848a201193d43cf62d3fefd51f6708193913a129c8d4c3432",
    "prose": "796135a531d879abb9cf1700fea178f2ff5b74ada3f9f7a842e7bf6aa31da9bb",
}
IDS = {
    "code": "f5972437ad75b776c8ec98147e08fab4dbba8875ad803622f6e64593d9d06c42",
    "prose": "876987838013fd9c199d694ac68050e2a89abfdb0cf395eec544113dcba11189",
}
STREAMS = [1, 4, 8, 16]
RATES = {"code": [94, 195, 331, 510], "prose": [79, 167, 285, 438]}
LIMIT = 256


def check(test, msg):
    if not test:
        raise ValueError(msg)


def checked(body, digest):
    check(hashlib.sha256(body).hexdigest() == digest, "Different public input")
    return body


def extract(root):
    texts = {
        k: checked((root / k).read_bytes(), h).decode("utf-8") for k, h in FILES.items()
    }
    rows = {}
    for line in texts["RESULTS.md"].splitlines():
        if not line.startswith("|"):
            continue
        cells = [x.strip() for x in line.strip("|").split("|")]
        if cells[0] in ("streams", "code prompts", "prose prompts"):
            rows[cells[0]] = [int(c) for c in cells[1:]]
    check(
        rows.pop("streams") == STREAMS
        and {k + " prompts": v for k, v in RATES.items()} == rows
        and ENGINE in texts["RESULTS.md"],
        "Changed GB10 table",
    )
    blocks = [
        ast.literal_eval(node.value)
        for node in ast.parse(texts["bench/decode.py"]).body
        if isinstance(node, ast.Assign)
        and getattr(node.targets[0], "id", None) == "PROMPTS"
    ]
    check(len(blocks) == 1 and tuple(blocks[0]) == KINDS, "Different request order")
    prompts = {k: blocks[0][k][0] for k in KINDS}
    for k, text in prompts.items():
        checked(text.encode(), TEXT_SHA[k])
    return prompts


def header(raw, f, seen, totals):
    checked(raw, f["hsh"])
    check(struct.unpack("<Q", raw[:8])[0] + 8 == len(raw) == f["hs"], "Header length")
    records = json.loads(raw[8:])
    ends = []
    for name, r in records.items():
        if name == "__metadata__":
            continue
        check(name not in seen, "Repeated tensor")
        seen[name] = f["name"]
        a, b = r["data_offsets"]
        count = math.prod(r["shape"])
        elem = {"BF16": 2, "U8": 1, "F8_E4M3": 1, "I64": 8, "F32": 4}[r["dtype"]]
        check(b - a == count * elem and count > 0, "Tensor byte length")
        ends.append((a, b))
        family = name.split(".")[int(name.startswith("model."))]
        if family == "language_model":
            family = (
                "experts"
                if ".mlp.experts." in name
                else "table"
                if ".ngram_embedding." in name
                else "other"
            )
        label = "scale" if "weight_scale" in name else "w"
        totals["/".join([family, r["dtype"], label])] += b - a
    p = 0
    for a, b in sorted(ends):
        check(a == p, "Hole or overlap")
        p = b
    check(p + len(raw) == f["bytes"], "Different shard length")


def read(root, name, f=None):
    if root is not None:
        return (root / ("headers" if f else "") / name).read_bytes()
    url = f"https://huggingface.co/{HUB}/resolve/{REVISION}/{name}"
    headers = {"Accept-Encoding": "identity"}
    n = f["hs"] if f else 12_000_000
    if f:
        headers["Range"] = f"bytes=0-{n - 1}"
    with urlopen(Request(url, headers=headers), timeout=40) as ans:
        if f:
            check(
                ans.status == 206
                and ans.getheader("Content-Range") == f"bytes 0-{n - 1}/{f['bytes']}",
                "Header range not honored",
            )
        return ans.read(n + 1)


def verify(root):
    files = {k: checked(read(root, k), v) for k, v in META.items()}
    sums = {
        name: sha
        for sha, name in map(str.split, files["SHA256SUMS"].decode().splitlines())
    }
    manifest = json.loads(files["model.safetensors.index.json"])
    seen = {}
    totals = collections.Counter()
    for f in SHARDS:
        check(sums[f["name"]] == f["sha"], "Different declared weight SHA")
        header(read(root, f["name"], f), f, seen, totals)
    check(
        seen == manifest["weight_map"]
        and len(seen) == 96297
        and totals == PAYLOAD
        and sum(totals.values()) == manifest["metadata"]["total_size"],
        "Unexpected tensor layout",
    )


RING_SOURCE = "c61077ed77034389e21f8a72deae5463674a5c6f89fc66ee0fcde822bb839c57"
RING_HEADER = "31ea406108ee5ae165733e4220bbc869f77b51dbae35213a5212e635cac061d2"
RING = {
    "index": 280,
    "lm_head": 318246912,
    "other": 3060525312,
    "visual": 893142496,
    "experts": 12635668480,
    "table": 8000179456,
}


def verify_ring(path):
    # The full file SHA-256 is checked during the reference load. This optional
    # check only reads the header and confirms the byte accounting.
    with path.open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        check(n == 260480, "Unexpected W3 header")
        index = json.loads(checked(f.read(n), RING_HEADER))
    index.pop("__metadata__")
    counts = collections.Counter()
    spans = []
    for name, row in index.items():
        a, b = row["data_offsets"]
        family = name.split(".")[int(name.startswith("model."))]
        if family == "language_model":
            family = (
                "experts"
                if ".mlp.experts." in name
                else "table"
                if ".ngram_embedding." in name
                else "index"
                if row["dtype"] == "I64"
                else "other"
            )
        counts[family] += b - a
        spans.append((a, b))
    offset = 0
    for a, b in sorted(spans):
        check(offset == a and b >= a, "W3 offset")
        offset = b
    check(
        counts == RING and offset + n + 8 == path.stat().st_size and len(index) == 1907,
        "W3 payload",
    )


def ring_budget():
    total = sum(RING.values())
    text = total - RING["visual"] - RING["index"]
    return {
        "source": RING_SOURCE,
        "shards": total + 260488,
        "headers": 260488,
        "groups": RING,
        "text": text,
        "text_bpw": text * 8 / TEXT,
        "experts_bpw": RING["experts"] * 8 / 32_212_254_720,
        "table_bpw": RING["table"] * 8 / 20_480_458_752,
    }


def budget():
    groups = collections.Counter()
    for key, value in PAYLOAD.items():
        groups[key.split("/")[0]] += value
    check(
        set(groups) == {"experts", "table", "other", "lm_head", "visual", "mtp"},
        "Missing groups",
    )
    total = sum(groups.values())
    size = sum(f["bytes"] for f in SHARDS)
    check(sum(f["hs"] for f in SHARDS) + total == size, "Overhead")
    text = total - groups["visual"] - groups["mtp"] - PAYLOAD["other/I64/w"]
    return {
        "groups": dict(groups),
        "index": PAYLOAD["other/I64/w"],
        "weights_and_scales": total,
        "headers": size - total,
        "shards": size,
        "text": text,
        "text_bpw": text * 8 / TEXT,
        "experts_bpw": groups["experts"] * 8 / 32_212_254_720,
        "table_bpw": groups["table"] * 8 / 20_480_458_752,
        "text_scales": sum(
            v
            for k, v in PAYLOAD.items()
            if k.endswith("/scale") and not k.startswith("mtp/")
        ),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--recipe", type=Path)
    p.add_argument("--cached", type=Path)
    action = p.add_mutually_exclusive_group()
    action.add_argument("--metadata", type=Path)
    action.add_argument("--online", action="store_true")
    a = p.parse_args()
    if a.recipe:
        extract(a.recipe)
    if a.metadata or a.online:
        verify(a.metadata)
    if a.cached:
        verify_ring(a.cached)
    print(budget(), ring_budget())
