"""Recompute the six VAE reconstruction comparisons from integer histograms."""

import argparse
import json
import math
from pathlib import Path

from identity import BLOBS, OPS, PEER, VARIANT, digest
from photo_inputs import FILES, REVISION, ROOT, ROUTES, SOURCES, TYPES, require
from vae_weights import CFG, MODEL, REV, SHA


def load(f):
    return json.loads(f.read_bytes())


def sha(h):
    return isinstance(h, str) and len(h) == 64 and len(bytes.fromhex(h)) == 32


def metrics(hist, n):
    cc = hist["channels"]
    pp = hist["pixels"]
    for counts, total in ((cc, 3 * n), (pp, n)):
        require(
            len(counts) == 256
            and all(type(x) is int and x >= 0 for x in counts)
            and sum(counts) == total,
            "Invalid bins",
        )
    a = b = 0
    for c, p in zip(reversed(cc), reversed(pp), strict=True):
        a += c
        b += p
        require(p <= c and b <= a <= 3 * b, "Inconsistent maximum channel deviation")
    sse = sum(i * i * v for i, v in enumerate(cc))
    return {
        "sse": sse,
        "psnr_db": 10 * math.log10(255**2 * 3 * n / sse) if sse else None,
        "channels_changed": 3 * n - cc[0],
        "pixels_changed": n - pp[0],
        "max": max(i for i, v in enumerate(pp) if v),
        "within1": sum(pp[:2]),
        "within4": sum(pp[:5]),
    }


def check_row(row, dtype, source):
    require(
        row["image"] == source and row["dtype"] == dtype and sha(row["input"]),
        "Wrong input",
    )
    n = source["height"] * source["width"]
    for name, keys in (("outputs", set(ROUTES)), ("latent", set("DK"))):
        a, b = row[name]
        require(
            set(a) == keys and a == b and all(map(sha, a.values())),
            "Changed repeated outputs",
        )
    rgb = row["rgb"]
    require(
        set(rgb) == set(row["source"]) == set(ROUTES)
        and all(map(sha, rgb.values()))
        and set(row["baseline"]) == set(ROUTES[1:]),
        "Missing combination",
    )
    original = {k: metrics(h, n) for k, h in row["source"].items()}
    base = {k: metrics(h, n) for k, h in row["baseline"].items()}
    for k, r in original.items():
        require(
            (r["sse"] == 0) == (rgb[k] == source["rgb_sha256"]),
            "Different reconstruction hash",
        )
    for k, r in base.items():
        require((r["sse"] == 0) == (rgb[k] == rgb["DD"]), "Different baseline hash")
        if row["outputs"][0][k] == row["outputs"][0]["DD"]:
            require(r["sse"] == 0, "Identical decoder changed RGB")
        x = original[k]["sse"]
        y = original["DD"]["sse"]
        # The 3 RGB arrays form a triangle under the Euclidean norm.
        require((x + y - r["sse"]) ** 2 <= 4 * x * y, "Impossible pair of errors")
    return {
        "image": source["file"],
        "dtype": dtype,
        "pixels": n,
        "latent_bits_equal": row["latent"][0]["D"] == row["latent"][0]["K"],
        "output_bits_equal": row["outputs"][0]["DD"] == row["outputs"][0]["KK"],
        "original": original,
        "baseline": base,
    }


def analyze(d):
    require(
        d["package"]
        == {"commit": PEER, "id": VARIANT, "source": BLOBS, "generated": OPS}
        and d["model"]
        == {"model": MODEL, "revision": REV, "weights": SHA, "config": CFG},
        "Changed sources",
    )
    require(
        d["gpu"] == "NVIDIA GB10"
        and d["sm"] == [12, 1]
        and d["tf32"] is False
        and d["sources"] == {k: digest(ROOT / k) for k in SOURCES}
        and d["versions"]
        == {
            "torch": "2.14.1+cu130",
            "triton": "3.8.0",
            "kernels": "0.19.1",
            "diffusers": "0.39.0",
            "pillow": "13.0.0",
            "numpy": "2.5.5",
        },
        "Different setup",
    )
    src = load(ROOT / "photos.json")
    for row, name in zip(src, FILES, strict=True):
        f = FILES[name]
        require(
            row["file"] == name
            and row["file_sha256"] == f["sha256"]
            and row["revision"] == REVISION
            and row["height"] == 8 * (f["height"] // 8)
            and row["width"] == 8 * (f["width"] // 8)
            and sha(row["rgb_sha256"])
            and row["pillow"] == d["versions"]["pillow"]
            and row["jpeg"] == "3.2.0",
            "Wrong photo",
        )
    cases = [(t, f) for t in TYPES for f in src]
    return [
        check_row(row, *item) for row, item in zip(d["results"], cases, strict=True)
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=ROOT)
    parser.add_argument("--write", action="store_true")
    ns = parser.parse_args()
    source = ns.folder / "photo-histograms.json"
    doc = {"source": digest(source), "rows": analyze(load(source))}
    out = ns.folder / "photo-summary.json"
    if ns.write:
        with out.open("x") as f:
            json.dump(doc, f, indent=2, allow_nan=False)
            f.write("\n")
    saved = load(out)
    # Only transcendental functions can vary by platform.
    for a, b in zip(doc["rows"], saved["rows"], strict=True):
        for table in ("original", "baseline"):
            for k, v in a[table].items():
                psnr = v.pop("psnr_db")
                ref = b[table][k].pop("psnr_db")
                require(
                    psnr == ref
                    or (
                        psnr is not None
                        and ref is not None
                        and math.isclose(psnr, ref, rel_tol=0, abs_tol=1e-11)
                    ),
                    "Changed PSNR",
                )
    require(doc == saved, "Changed statistics")
    print(len(doc["rows"]), "VAE reconstruction comparisons")
