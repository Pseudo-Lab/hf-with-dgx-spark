"""Fixed GB10 sample and explicit byte limits. No other shapes or methods."""

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
FILES = {
    "hf_bundle.py": "6a3be9f7bd5f649a790e71b15c48e9858e04c5f64360da717200d5b31acc7118",
    "inputs/sweep.json": "0c2c675886ac3540987d639a7942dd454f7fb59b61ce3d08761a1f4052b224cf",
    "sweep.py": "e5dfe352556481ea7d2963ca78eb1541a76f78507b95c42fb9b7d497625d867a",
}
SEEDS = [6611, 7721, 8831, 9941, 11051]
IDS = [
    "b8cb1872ce32a5bf",
    "19944d9c6652edf3",
    "e841ccc9323cfe6d",
    "a4ac52639a4fdab4",
    "b117e6fee6bf4d36",
    "7b1c157ab75be962",
    "b4920b5e01ed501c",
    "0ed15fff6711b9c8",
    "8723d223f72d3316",
    "75182b83c79b9cb1",
    "a1bebdfed3ee1df6",
    "a22d80172d25d557",
    "57118d44b755ac5a",
    "7dd6d5ae0fcc6e00",
    "41c35de4dae1dff8",
    "e9753ad5a6392d00",
]
MANIFEST = "1f23ff6c98cc3d4026c562605113f8545e3ecd81e5ed2b159d5d33079cf0d348"
HUB = "58c4304249110a304016ad2507259f9e63a3e752"
DAO = "a135446e42dc6af8c8e9047d55ec7632dc09dfe9"
INTERFACES = {
    "hf_stock": "5926ab3c6c9b134c2f1f72bab589c6ae576bff3d80ed34288c171dec3cfb8967",
    "dao_full": "65ed65f9c12f0ca6022bcafe14a2054029bab33c1f99eff10665cdcb14136ae0",
}
DEPTH = 8
BUDGET = 99 * 1024
METHODS = (
    "hf_stock",
    "dao_full",
    *(f"tile_{m}x{n}" for m in (64, 128) for n in (32, 64, 128)),
)


def require(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def digest(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("ascii")).hexdigest()


def verify_cases(cases):
    require(
        [c["id"] for c in cases] == IDS and digest(cases) == MANIFEST, "Different cases"
    )
    for c in cases:
        b, q, k, h, g, d, v = c["shape"]
        require(
            c["split"] == "discovery" and "methods" not in c and not c.get("aa"),
            "Changed sampling",
        )
        require(
            d == v and d in (64, 96, 128, 192) and d % 16 == 0, "Expected equal widths"
        )
        require(
            h % g == 0 and b * q * k * h <= 16777216 and 0 < q <= k, "Unsupported size"
        )
        require(
            c["dtype"] in ("bf16", "fp16") and c["mask"] in ("dense", "causal"),
            "Changed setup",
        )
    return cases


def select(directory):
    for name, h in FILES.items():
        require(sha(directory / name) == h, "Wrong PR source " + name)
    data = json.loads((directory / "inputs/sweep.json").read_bytes())
    require(data["seeds"] == SEEDS, "Seed sequence")
    lookup = {c["id"]: c for c in data["cases"]}
    return verify_cases([lookup[k] for k in IDS])


def methods(c):
    d = c["shape"][-1]
    hf = (128, 128 if d == 64 else 64)
    if d > 64:
        dao = (64, 64)
    else:
        dao = (64, 128) if c["mask"] == "causal" else (128, 64)
    result = {"hf_stock": hf, "dao_full": dao}
    for key in METHODS[2:]:
        a, b = key[5:].split("x")
        result[key] = (int(a), int(b))
    # Each selected width is aligned. For these shapes the output aliases Q.
    return {
        k: {"mn": [m, n], "bytes": 2 * d * (m + 2 * n)} for k, (m, n) in result.items()
    }


def timed(c):
    # Preselect only the width in K/V used by the published HF policy.
    n = methods(c)["hf_stock"]["mn"][1]
    return ["hf_stock", f"tile_128x{n}", f"tile_64x{n}"]


def schedule(c):
    # Each seed appears once in each direction. Rotate which route goes first.
    names = timed(c)
    rows = []
    for i, seed in enumerate(SEEDS):
        j = (i + IDS.index(c["id"])) % len(names)
        order = names[j:] + names[:j]
        rows.append([seed, order])
    return rows + [[seed, order[::-1]] for seed, order in reversed(rows)]
