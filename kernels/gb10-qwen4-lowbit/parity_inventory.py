"""Verify the private control and H16 safetensors, without saving their values."""

import hashlib
import json
import math

import budgets
import evidence as ev

BASE = "ring-mid"
CODED = "parity-h16"
NAMES = (BASE, CODED)
ROOT = "model.language_model.layers."
PARTS = {"up": (1024, 2048), "down": (2048, 512)}
STRIDES = {
    "BF16": 2,
    "F16": 2,
    "F32": 4,
    "I8": 1,
    "U8": 1,
    "I16": 2,
    "I32": 4,
    "I64": 8,
}


def _once(items):
    result = dict(items)
    ev.check(len(result) == len(items), "Duplicate key")
    return result


def inspect_file(path):
    """Read in file order. Hash each original byte exactly once per digest."""
    entire = hashlib.sha256()
    tensors = {}
    with path.open("rb") as src:
        raw = src.read(8)
        length = int.from_bytes(raw, "little")
        ev.check(
            len(raw) == 8 and 0 < length <= 4 * 2**20, "Unreasonable tensor header"
        )
        body = src.read(length)
        ev.check(len(body) == length, "Truncated header")
        entire.update(raw)
        entire.update(body)
        header = json.loads(body, object_pairs_hook=_once)
        meta = header.pop("__metadata__")
        cursor = 0
        for name, entry in sorted(header.items(), key=lambda p: p[1]["data_offsets"]):
            first, last = entry["data_offsets"]
            dims = entry["shape"]
            dtype = entry["dtype"]
            ev.check(
                type(first) is int
                and type(last) is int
                and first == cursor
                and dtype in STRIDES
                and type(dims) is list
                and all(type(i) is int and i >= 0 for i in dims)
                and last - first == math.prod(dims) * STRIDES[dtype],
                "Unexpected tensor boundaries",
            )
            current = hashlib.sha256()
            while cursor < last:
                data = src.read(min(4 * 2**20, last - cursor))
                ev.check(bool(data), "Truncated weights")
                current.update(data)
                entire.update(data)
                cursor += len(data)
            tensors[name] = [dtype, dims, last - first, current.hexdigest()]
        ev.check(not src.read(1), "Trailing file data")
    return meta, tensors, entire.hexdigest(), 8 + length


def separate(tensors, coded, *, mask=None):
    """Peel off only the residuals. Preserve names, types, dimensions and bits."""
    common, extras = {}, {}
    if mask is None:
        mask = [3 if coded else 0] * 40
    else:
        ev.check(
            coded
            and len(mask) == 40
            and all(type(m) is int and 0 <= m <= 3 for m in mask),
            "Invalid mask",
        )
    remaining = dict(tensors)
    for i in range(40):
        for part, (m, k) in PARTS.items():
            selected = mask[i] & (2 if part == "up" else 1)
            prefix = "base." if selected else ""
            start = f"{ROOT}{i}.mlp.experts.{part}."
            for suffix, dtype, dims in (
                ("low", "I16", [256, m, k // 8]),
                ("high", "I16", [256, m, k // 16]),
                ("column", "F16", [256, k]),
                ("scale", "F16", [256, m, k // 128]),
                ("bias", "F16", [1024, 2]),
            ):
                item = remaining.pop(start + prefix + suffix, None)
                ev.check(
                    item is not None and item[:2] == [dtype, dims],
                    "Missing or wrong expert tensor",
                )
                common[start + suffix] = item
            if selected:
                code = remaining.pop(start + "code", None)
                tag = remaining.pop(start + "tag", None)
                ev.check(
                    code is not None
                    and code[:3]
                    == ["I32", [256, m, k // 128, 3], 256 * m * k // 128 * 12]
                    and tag == ["U8", [0], 0, hashlib.sha256().hexdigest()],
                    "Incorrect H16 side information",
                )
                extras[start + "code"] = code
    ev.check(not any(".mlp.experts." in k for k in remaining), "Unknown expert data")
    common.update(remaining)
    return common, extras


def groups(common):
    result = {}
    for group in ("routed", "ple", "other"):
        keep = {}
        for name, item in common.items():
            category = (
                "routed"
                if ".mlp.experts." in name
                else "ple"
                if name.startswith(ROOT + "1.ple.ple_embedding.ngram_embedding.")
                else "other"
            )
            if category == group:
                keep[name] = item
        result[group] = [
            len(keep),
            sum(t[2] for t in keep.values()),
            ev.fingerprint(keep),
        ]
    return result


def audit(private, models):
    result = {}
    control = None
    for name in NAMES:
        coded = name == CODED
        meta, tensors, digest, n = inspect_file(private / (name + ".safetensors"))
        expected = {
            "plan": [[3, 3]] * 40,
            "ple_bits": 3,
            "group": 128,
            "compact": True,
            "dense": "hybrid",
        }
        if coded:
            expected["sign_code"] = "h16"
        ev.check(
            meta["format"]
            == "gb10-qwen4-lowbit-" + ("parity" if coded else "tailbit") + "-v1"
            and json.loads(meta["layout"], object_pairs_hook=_once) == expected,
            "Unexpected format",
        )
        common, extras = separate(tensors, coded)
        if control is None:
            control = common
        ev.check(common == control, "Base tensor differs")
        result[name] = {
            "sha256": digest,
            "bytes": n + sum(item[2] for item in tensors.values()),
            "header": n,
            "groups": groups(common),
            "residuals": len(extras),
            "extra_bytes": sum(item[2] for item in extras.values()),
            "extra_sha256": ev.fingerprint(extras),
        }
    result["verified"] = ev.fingerprint(result)
    validate(result, models)
    return result


def validate(data, models):
    ev.check(
        set(data) == {*NAMES, "verified"}
        and data["verified"] == ev.fingerprint({n: data[n] for n in NAMES}),
        "Changed parity cache audit",
    )
    standard = budgets.parity_storage(3, 0, 0)
    delta = 12 * budgets.EXPERTS // 128
    expected = {
        "routed": standard["expert_codes_bytes"] + standard["expert_metadata_bytes"],
        "ple": standard["ple_bytes"],
        "other": standard["packed_linear_bytes"] + standard["other_bytes"] + 280,
    }
    for name in NAMES:
        row, model = data[name], models[name]
        coded = name == CODED
        checks = model["cache"]
        ev.sha(row["sha256"])
        ev.sha(row["extra_sha256"])
        ev.check(
            row["sha256"] == checks["sha256"]
            and row["bytes"] == checks["bytes"]
            and type(row["header"]) is int
            and 8 < row["header"] <= 4 * 2**20 + 8
            and row["bytes"] - row["header"] == model["model_bytes"]
            and row["residuals"] == (80 if coded else 0)
            and row["extra_bytes"] == (delta if coded else 0)
            and (row["extra_sha256"] == ev.fingerprint({})) == (not coded)
            and set(row["groups"]) == set(expected),
            "Incorrect cache summary",
        )
        for key, (count, nbytes, digest) in row["groups"].items():
            ev.sha(digest)
            ev.check(
                type(count) is int
                and count > 0
                and nbytes == expected[key]
                and (key != "routed" or count == 400),
                "Changed payload size",
            )
    ev.check(
        data[BASE]["groups"] == data[CODED]["groups"]
        and models[BASE]["stripped"]
        == {"source": data[CODED]["sha256"], "bytes": delta}
        and data[BASE]["sha256"] != data[CODED]["sha256"],
        "Unmatched cache pair",
    )
