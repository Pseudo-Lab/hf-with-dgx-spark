"""Check both bit350 manifests. Read only Hub metadata, never execute remote code."""

import argparse
import json
from collections import Counter
from pathlib import Path

import biltiq_peer as peer
import biltiq_weights as w
import evidence as ev
import spark_receipts as s

MODEL = "kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4"
RUN = "qwen4-35b-a3b-kindlingai-tessera-v080-bit350"
BASE = "c06f0c19d9411aba77f8d5948f69ae825c7161cb"
SUBMITTED = "161790ba2d977a2e954fbef3b63a50f693418761"
SECOND = "c70d90fe50038aa57c51f7b1ecdb4f73555804e5"
FILE = "manifests/exlr8-manifest-bit350.safetensors"
DIGESTS = {
    SUBMITTED: "62cd3dcbb10f13df3e800fa322a778d95bdda069c01a194dfa984aea4caaedc3",
    SECOND: "b9c58ff42cadefdbcdf2fe667ca1148ce71c1351f8afe66f6a41ea819a3a14f3",
}
PROJECTIONS = ("gate", "up", "down")
WEIGHTS = 2048 * 512
OLD_PLE = 40_960_917_504
DEST = s.DEST / "bit350.json"
PIN = "f71bcc38937915a73009c078b29e6a08c8957bc3828c20c3a4c554d9b6f9c433"


def expand(m, submitted):
    s.check(
        m["name"] == "bit350"
        and m["format"] == "exlr8-v4-manifest"
        and m["num_experts"] == 256
        and m["hidden_size"] == 2048
        and m["moe_intermediate_size"] == 512
        and set(m["layers"]) == set(map(str, range(40))),
        "Wrong routed geometry",
    )
    if submitted:
        s.check(m["source"] == "Qwen/Qwen4-35B-A3B @ " + BASE, "Wrong BF16 source")
    else:
        s.check(m["ple"] == "bf16", "Wrong second embedding profile")
    rows = []
    for i in range(40):
        layer = m["layers"][str(i)]
        s.check(set(layer) == set(PROJECTIONS), "Different projection")
        cols = []
        for field in PROJECTIONS:
            value = layer[field]
            if submitted:
                s.check(type(value) is int and value in (3, 4), "Expected layer width")
                col = [value] * 256
            elif type(value) in (int, float):
                # A projection with one width for all 256 experts has a compact scalar encoding.
                col = [value] * 256
            else:
                s.check(
                    type(value) is list and len(value) == 256, "Expected expert widths"
                )
                col = value
            s.check(
                all(type(x) in (int, float) and x in (2, 3, 4, 4.5) for x in col),
                "Unsupported width",
            )
            cols.append(col)
        rows.append(list(zip(*cols, strict=True)))
    return rows


def stats(m, rev):
    layers = expand(m, rev == SUBMITTED)
    flat = [triple for layer in layers for triple in layer]
    joint = Counter(flat)
    total = sum(int(sum(t) * 2) * n for t, n in joint.items())
    return {
        "model": MODEL,
        "revision": rev,
        "manifest": FILE,
        "lfs": DIGESTS[rev],
        "bins": [[*t, n] for t, n in sorted(joint.items())],
        "layout": ev.fingerprint(layers),
        "uniform_layers": sum(
            len({x for row in layer for x in row}) == 1 for layer in layers
        ),
        "widths": {
            field: sorted([k, v] for k, v in Counter(col).items())
            for field, col in zip(PROJECTIONS, zip(*flat, strict=True), strict=True)
        },
        "same_gate_up": sum(g == u for g, u, _ in flat),
        "same_three": sum(g == u == d for g, u, d in flat),
        "nominal_bpw": total / (2 * len(flat) * 3),
        "code_bytes": total * WEIGHTS // 16,
    }


def check_source(api, rev, expected):
    hub = api.model_info(
        "Qwen/Qwen4-35B-A3B", revision=rev, files_metadata=True, timeout=45
    )
    names = {
        x.rfilename: x.lfs.sha256
        for x in hub.siblings
        if x.rfilename.endswith(".safetensors")
    }
    s.check(
        hub.sha == rev
        and sorted(names) == w.SHARDS
        and ev.fingerprint(names) == expected,
        "Changed Qwen weight objects",
    )
    return expected


def fetch(api, repo):
    row = next(x for x in s.frozen()["runs"] if x["id"] == RUN)
    entry = s.asset(repo, f"leaderboard/runs/{RUN}/entry.json", row["files"]["entry"])
    s.check(
        s.primary(row)
        and entry["precision_source"]
        == f"https://huggingface.co/{MODEL}/blob/{SUBMITTED}/{FILE}",
        "Unlinked benchmark",
    )
    data = {
        "entry": row["files"]["entry"],
        "run": RUN,
        "qwen": {
            BASE: check_source(api, BASE, w.OLD_MANIFEST),
            w.CURRENT: check_source(api, w.CURRENT, w.NEW_MANIFEST),
        },
    }
    for rev, expected in DIGESTS.items():
        card = api.model_info(MODEL, revision=rev, files_metadata=True, timeout=45)
        files = {sibling.rfilename: sibling for sibling in card.siblings}
        s.check(
            card.sha == rev and files[FILE].lfs.sha256 == expected,
            "Different Hub manifest",
        )
        if rev == SUBMITTED:
            data["embedding_bytes"] = files["ple/exlr8-ple-L001.bin"].size
            s.check(data["embedding_bytes"] == OLD_PLE, "Wrong PLE file")
        header = api.parse_safetensors_file_metadata(
            MODEL, FILE, revision=rev, timeout=45
        )
        data[rev] = stats(json.loads(header.metadata["manifest"]), rev)
    return data


def offline(path=DEST):
    raw = path.read_bytes()
    s.check(s.digest(raw) == PIN, "Changed bit350 data")
    d = json.loads(raw)
    weights = ev.read(s.DEST.parent / "biltiq/weights.json")
    s.check(
        ev.fingerprint(weights) == peer.WEIGHTS
        and d["qwen"]
        == {BASE: weights["prior_manifest"], w.CURRENT: weights["current_manifest"]}
        and len(weights["changes"]) == 31
        and all(n.startswith("mtp.") for n in weights["changes"]),
        "Different target weights",
    )
    r = next(x for x in s.frozen()["runs"] if x["id"] == RUN)
    s.check(s.primary(r) and d["entry"] == r["files"]["entry"], "Different public run")
    for rev in DIGESTS:
        x = d[rev]
        rows = x["bins"]
        n = sum(v[-1] for v in rows)
        total = sum(sum(v[:3]) * v[-1] for v in rows)
        s.check(
            n == 10_240
            and x["code_bytes"] == total * WEIGHTS / 8
            and x["nominal_bpw"] == total / (n * 3)
            and round(x["nominal_bpw"], 3) == 3.5,
            "Wrong average code width",
        )
        print(
            rev[:8],
            x["nominal_bpw"],
            x["code_bytes"],
            x["uniform_layers"],
            x["same_three"],
        )
    return d


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--repo",
        type=Path,
        help="Check against a local bare SparkModelBench mirror and the public Hub",
    )
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    if a.write and a.repo is None:
        p.error("--write requires --repo")
    if a.repo is not None:
        from huggingface_hub import HfApi

        raw = s.pack(fetch(HfApi(token=False), a.repo))
        s.check(s.digest(raw) == PIN, "Public sources changed")
        if a.write:
            DEST.write_bytes(raw)
        s.check(DEST.read_bytes() == raw, "Different bit350 comparison")
    offline()


if __name__ == "__main__":
    main()
