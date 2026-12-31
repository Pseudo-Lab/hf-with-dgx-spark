"""Compare the same Qwen4 text target across GSQ-RCO GGUF and local W3.

Only --snapshot imports gguf. Reread headers with the pinned llama.cpp checkout.
The runner verifies the file SHA256s separately before inference.
"""

import argparse
import csv
import hashlib
import io
from math import prod
from pathlib import Path

import budgets as b
import evidence as ev
import footprint
import gsq_check as g

MODES = ("iq2-s", "iq3-xxs", "q3-k")
COLUMNS = tuple(g.MODES[m] for m in MODES)
HEADERS = "0205f56d0d58fb0c67858f5ac942d042bb74a22ca30601177c01cf3d37f997e7"
# (elements per block, bytes including scales). gguf-py, revision gsq_check.cs.CPP.
TYPES = {
    "F32": (1, 4),
    "BF16": (1, 2),
    "Q8_0": (32, 34),
    "Q2_0": (64, 18),
    "Q2_K": (256, 84),
    "Q3_K": (256, 110),
    "Q4_K": (256, 144),
    "Q5_K": (256, 176),
    "Q6_K": (256, 210),
    "IQ2_XXS": (256, 66),
    "IQ2_XS": (256, 74),
    "IQ3_XXS": (256, 98),
    "IQ1_S": (256, 50),
    "IQ3_S": (256, 110),
    "IQ2_S": (256, 82),
    "IQ4_XS": (256, 136),
    "IQ1_M": (256, 56),
}
EMBED = ev.V * 2048
DRAFT = 858_624_768


def cost(shape, kind):
    n, z = TYPES[kind]
    ev.check(all(x > 0 for x in shape) and shape[0] % n == 0, "Invalid GGUF block")
    return prod(shape) // n * z


def read_header(root, key):
    import gguf

    path = root / key
    size = g.MANIFEST["files"][key]["bytes"]
    ev.check(path.stat().st_size == size, "Different GGUF size")
    r = gguf.GGUFReader(str(path))
    ev.check(
        [r.fields["split." + k].contents() for k in ("no", "count", "tensors.count")]
        == [int(key == g.TABLE), 2, 912],
        "Unexpected GGUF split",
    )
    cursor = 192 if key == g.TABLE else 11_006_752
    rows = {}
    for t in r.tensors:
        shape = tuple(map(int, t.shape))
        kind = t.tensor_type.name
        ev.check(
            t.name not in rows
            and t.data_offset == cursor
            and t.n_elements == prod(shape)
            and t.n_bytes == cost(shape, kind)
            and gguf.GGML_QUANT_SIZES[t.tensor_type] == TYPES[kind],
            "Changed GGUF layout",
        )
        cursor += int(t.n_bytes)
        rows[t.name] = (shape, kind)
    ev.check(cursor == size, "Unexpected padding")
    return rows


def encode(rows):
    stream = io.StringIO()
    csv.writer(stream, lineterminator="\n").writerows(rows)
    return stream.getvalue()


def extract(root):
    shared = read_header(root, g.TABLE)
    weights = [read_header(root, g.inputs(mode)[0]) for mode in MODES]
    shapes = {k: v[0] for k, v in weights[0].items()}
    ev.check(
        len(shapes) == 911
        and shared == {"per_layer_token_embd.weight": ((128, b.ROWS), "BF16")}
        and not shared.keys() & shapes.keys()
        and all({k: v[0] for k, v in m.items()} == shapes for m in weights),
        "Changed tensor names or shapes",
    )
    for m in weights:
        m.update(shared)
    return encode(
        [
            ("name", "shape", *COLUMNS),
            *(
                (k, "x".join(map(str, shape)), *(m[k][1] for m in weights))
                for k, (shape, _) in weights[0].items()
            ),
        ]
    )


def summary(name, experts, ple, text, draft, prefill):
    # As on the public model card, keep the output projection in the core.
    core = text - ple - 2 * EMBED
    return {
        "name": name,
        "expert_bytes": experts,
        "expert_bpw": 8 * experts / b.EXPERTS,
        "core_bytes": core,
        "core_bpw": 8 * core / (footprint.TEXT - b.PLE - EMBED),
        "embedding_bytes": 2 * EMBED,
        "ple_bytes": ple,
        "text_bytes": text,
        "text_bpw": 8 * text / footprint.TEXT,
        "mtp_bytes": draft,
        "extra_prefill_bytes": prefill,
    }


def totals(ledger, column):
    n = exp = mtp = table = payload = experts = draft = 0
    seen = set()
    reader = csv.DictReader(io.StringIO(ledger))
    ev.check(reader.fieldnames == ["name", "shape", *COLUMNS], "Unexpected columns")
    for r in reader:
        k = r["name"]
        shape = tuple(map(int, r["shape"].split("x")))
        count = prod(shape)
        size = cost(shape, r[column])
        ev.check(k not in seen, "Repeated tensor")
        seen.add(k)
        payload += size
        if k.startswith("blk.40."):
            mtp += size
            draft += count
            continue
        n += count
        if k.endswith("_exps.weight"):
            experts += count
            exp += size
        if k == "per_layer_token_embd.weight":
            table = size
        if k == "token_embd.weight":
            ev.check(count == EMBED and size == 2 * EMBED, "Input embedding")
    keys = g.inputs(MODES[COLUMNS.index(column)])
    ev.check(
        len(seen) == 912
        and "token_embd.weight" in seen
        and experts == b.EXPERTS
        and draft == DRAFT
        and n == footprint.TEXT
        and table == 2 * b.PLE
        and payload + 11_006_752 + 192
        == sum(g.MANIFEST["files"][k]["bytes"] for k in keys),
        "Incompatible GGUF accounting",
    )
    return summary(column, exp, table, payload - mtp, mtp, 0)


def local(label, folder):
    s = b.parity_storage(3, 0, 120 if label == "parity-h16" else 0)
    w = ev.read(folder / "parity-model/payload.json")[label]
    target = ev.read(folder / "parity-model" / (label + ".json"))
    run = ev.read(folder / "h16-answers" / (label + ".json"))
    exp = w["groups"]["routed"][1] + w["extra_bytes"]
    ple = w["groups"]["ple"][1]
    ev.check(
        target["cache"]["sha256"] == w["sha256"]
        and exp == s["expert_codes_bytes"] + s["expert_metadata_bytes"]
        and ple == s["ple_bytes"]
        and exp + ple + w["groups"]["other"][1]
        == target["model_bytes"]
        == s["model_bytes"] + 280,
        "Incompatible local accounting",
    )
    text = footprint.aligned(target["model_bytes"])["text_bytes"]
    return summary(
        label,
        exp + s["shared_bytes"],
        ple,
        text + s["shared_bytes"],
        run["draft_bytes"],
        run["prefill_bytes"],
    )


def calculate(ledger, folder):
    ev.check(
        g.cs.sha(g.MANIFEST_PATH) == g.MANIFEST_SHA
        and hashlib.sha256(ledger.encode()).hexdigest() == HEADERS,
        "Different GGUF headers",
    )
    g.cs.totals(ev.read(folder / "community/footprint.json"))
    result = [totals(ledger, c) for c in COLUMNS] + [
        local(tag, folder) for tag in ("ring-mid", "parity-h16")
    ]
    return encode([result[0].keys(), *(row.values() for row in result)])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", nargs="?", default=g.OUT, type=Path)
    p.add_argument("--snapshot", type=Path)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    archive = args.out / "tensors.csv"
    table = args.out / "sizes.csv"
    ledger = extract(args.snapshot) if args.snapshot else archive.read_bytes().decode()
    summary = calculate(ledger, g.OUT.parent)
    if args.write:
        ev.check(args.snapshot is not None, "Regenerate from original files")
        args.out.mkdir(exist_ok=True, parents=True)
        archive.write_bytes(ledger.encode())
        table.write_bytes(summary.encode())
    ev.check(
        ledger.encode() == archive.read_bytes()
        and summary.encode() == table.read_bytes(),
        "GSQ-RCO storage mismatch",
    )
    print(
        "GSQ-RCO, three pairs of GGUF files, 912 tensors each. Two local W3 profiles."
    )


if __name__ == "__main__":
    main()
