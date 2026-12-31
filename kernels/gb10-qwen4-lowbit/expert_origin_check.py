"""Check offset evidence without publishing checkpoint words or issuing GPU file reads."""

import argparse
import hashlib
import json
import mmap
import os
from pathlib import Path

import evidence as ev
import expert_incident_check as incident

RECORD = "c6fcd95b721f48edd9e3010f4becb93bf2ffb560e3c27b5e905746494d78ee0a"
PAGE = 4096
SPAN = 65536
LENGTH = 32
SIZE = 113_646_722_552


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def digest(raw):
    return [sha(raw), sha(raw[::2]), sha(raw[1::2])]


def offsets(folder, d):
    """Bind each sample to its first affected page and the original incident."""
    failure = ev.read(folder / "failure.json")
    ev.check(ev.fingerprint(failure) == incident.FAILURE, "Changed incident")
    files = d["files"]
    ev.check(
        len(files) == 33
        and sum(x[1] for x in files) == SIZE
        and set(d["diagnostics"]) == {"case-5", "case-2"},
        "Unexpected checkpoint or run set",
    )
    for i, (name, length, start, header) in enumerate(files, 1):
        ev.check(
            name == f"model-{i:05d}-of-00033.safetensors" and 8 < start < length,
            "Unexpected shard",
        )
        ev.sha(header)
    traces = {}
    for name, key in d["diagnostics"].items():
        trace = ev.read(folder / f"{name}.json")
        ev.check(
            ev.fingerprint(trace) == key == failure["postmortems"][name],
            "Unrelated trace",
        )
        for p in trace["positions"]:
            traces[p["index"]] = (name, p)
    ev.check(
        sorted(traces)
        == sorted(s["i"] for s in d["samples"])
        == [65, 66, 70, 74, 75, 76, 77, 78, 79],
        "Missing first mismatch",
    )
    for s in d["samples"]:
        i = s["i"]
        name, p = traces[i]
        t = s["expected"]
        f, addr, within = t["file"], t["offset"], t["within"]
        local_page, off = divmod(p["offset"] + within, PAGE)
        target = f"model.language_model.layers.{i // 2}.mlp.experts."
        target += "down_proj" if i % 2 else "gate_up_proj"
        ev.check(
            s["trial"] == name
            and t["key"] == target
            and within == 2 * s["first"]
            and within >= 0
            and within + LENGTH <= (1 << (29 if i % 2 else 30))
            and local_page == p["min_page"]
            and addr % PAGE == off == s["offset"]
            and off + LENGTH <= PAGE
            and 0 <= f < len(files)
            and files[f][2] <= addr - within
            and addr + LENGTH <= files[f][1],
            "Wrong matrix or starting byte",
        )
        (lo,) = s["lower"]
        (hi,) = s["upper"]
        delta = (addr % SPAN) // PAGE
        source = (
            target
            if i != 65
            else "model.language_model.layers.32.linear_attn.in_proj_qkv.weight"
        )
        ev.check(
            delta in (1, 2, 3)
            and lo["file"] == f
            and lo["offset"] == addr // SPAN * SPAN + off
            and lo["key"] == source
            and lo["within"] >= 0
            and (i == 65 or lo["within"] + delta * PAGE == within)
            and hi == (t if i == 78 else lo)
            and s["full"] == ([] if i == 78 else [lo]),
            "Different preceding page or byte lane",
        )
        a, b = s["observed_sha256"], s["expected_sha256"]
        ev.check(
            len(a) == len(b) == 3
            and a[0] != b[0]
            and a[1] != b[1]
            and (a[2] == b[2]) is (i == 78),
            "Different byte signature",
        )
        for h in a + b:
            ev.sha(h)
    ev.check(ev.fingerprint(d) == RECORD, "Changed offset evidence")


def checkpoint(root, d):
    index = (root / "model.safetensors.index.json").read_bytes()
    ev.check(sha(index) == d["index_sha256"], "Wrong checkpoint index")
    names = json.loads(index)["weight_map"]
    headers = []
    for file, length, start, signature in d["files"]:
        p = root / file
        ev.check(p.stat().st_size == length, "Different file size")
        with p.open("rb") as f:
            raw = f.read(start)
        ev.check(
            sha(raw) == signature and 8 + int.from_bytes(raw[:8], "little") == start,
            "Different safetensors header",
        )
        headers.append(json.loads(raw[8:]))

    def read(location):
        i, key = location["file"], location["key"]
        file, _, start, _ = d["files"][i]
        info = headers[i][key]
        a, b = info["data_offsets"]
        src = start + a + location["within"]
        ev.check(
            names[key] == file
            and info["dtype"] == "BF16"
            and location["offset"] == src
            and src + LENGTH <= start + b,
            "Unrelated tensor extent",
        )
        with (root / file).open("rb") as f:
            f.seek(src)
            raw = f.read(LENGTH)
        ev.check(len(raw) == LENGTH, "Short read")
        return raw

    samples = []
    for s in d["samples"]:
        expected = read(s["expected"])
        low, high = read(s["lower"][0]), read(s["upper"][0])
        candidate = bytearray(LENGTH)
        candidate[::2], candidate[1::2] = low[::2], high[1::2]
        ev.check(
            digest(expected) == s["expected_sha256"]
            and digest(candidate) == s["observed_sha256"]
            and all(
                expected[j : j + 2] != candidate[j : j + 2] for j in range(0, LENGTH, 2)
            ),
            "Expected or reconstructed sample differs from the recorded SHA-256",
        )
        samples.append(bytes(candidate))
    return samples


def scan(root, d, samples):
    """Exhaust eligible, same-in-page locations. Use O_DIRECT to limit cache pressure."""
    import numpy as np

    ev.check(os.sysconf("SC_PAGE_SIZE") == PAGE, "Use 4 KiB Linux pages")
    fields = ("lower", "upper", "full")
    hits = [{k: [] for k in fields} for _ in samples]
    block = 16 << 20
    with mmap.mmap(-1, block) as buf:
        for i, (name, length, _, _) in enumerate(d["files"]):
            fd = os.open(root / name, os.O_RDONLY | os.O_DIRECT)
            try:
                for start in range(0, length, block):
                    n = os.preadv(fd, [buf], start)
                    ev.check(n == min(length - start, block), "Short direct read")
                    for s, value, match in zip(
                        d["samples"], samples, hits, strict=True
                    ):
                        off = s["offset"]
                        count = (n - LENGTH - off) // PAGE + 1
                        if count < 1:
                            continue
                        # Filter on four low or high bytes, then compare all 16.
                        data = np.ndarray(
                            (count,),
                            dtype="<u8",
                            buffer=buf,
                            offset=off,
                            strides=(PAGE,),
                        )
                        word = int.from_bytes(value[:8], "little")
                        for lane, key in enumerate(fields[:2]):
                            mask = 0x00FF00FF00FF00FF << (lane * 8)
                            for j in np.flatnonzero((data & mask) == (mask & word)):
                                pos = off + int(j) * PAGE
                                raw = buf[pos : pos + LENGTH]
                                if raw[lane::2] != value[lane::2]:
                                    continue
                                pair = (i, start + pos)
                                ev.check(
                                    not match[key], "Repeated same-offset candidate"
                                )
                                match[key].append(pair)
                                if not lane and raw == value:
                                    match["full"].append(pair)
                        del data
            finally:
                os.close(fd)
    for s, result in zip(d["samples"], hits, strict=True):
        for key in fields:
            ev.check(
                [(x["file"], x["offset"]) for x in s[key]] == result[key],
                "Different set of same-offset candidates",
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", nargs="?", type=Path, default=incident.OUT)
    p.add_argument(
        "--checkpoint",
        type=Path,
        help="Reconstruct nine samples from local Qwen4 shards",
    )
    p.add_argument(
        "--scan",
        action="store_true",
        help="Scan 33 local files using NumPy and Linux direct I/O",
    )
    a = p.parse_args()
    if a.scan and not a.checkpoint:
        p.error("--scan requires --checkpoint")
    d = ev.read(a.folder / "origins.json")
    offsets(a.folder, d)
    print("9 offset records linked to two diagnostics, including one split-byte result")
    if a.checkpoint:
        samples = checkpoint(a.checkpoint, d)
        print("All 9 expected and candidate 32-byte SHA-256 values match")
        if a.scan:
            scan(a.checkpoint, d, samples)
            print(SIZE, "bytes searched at matching offsets within 4 KiB pages")


if __name__ == "__main__":
    main()
