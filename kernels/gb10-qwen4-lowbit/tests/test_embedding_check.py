"""Compare two independent encodings including literal and padding boundaries."""

import hashlib
import struct

import numpy as np
import pytest

import embedding_check as audit
import embedding_oracle as host


def result(ref, buffers):
    for key, values in buffers.items():
        assert ref["bytes"][key] == len(values)
        assert ref["sha256"][key] == hashlib.sha256(values).hexdigest()


def test_token_stream():
    x = np.arange(65536, dtype="<u2").reshape(-1, 2048)
    np.random.default_rng(741).shuffle(x.reshape(-1))
    x[0] = 119 << 7
    x[1] = 117 << 7
    x[2, ::2] = 122 << 7
    data = {k: bytearray() for k in ("weight", "tags", "offsets", "tail")}
    data["offsets"] += bytes(4)
    for group in x.reshape(-1, 128):
        codes = []
        for word in group.tolist():
            exponent = (word >> 7) & 255
            codes.append(exponent - 119 if exponent in (119, 120, 121) else 3)
            data["weight"].append((word & 127) | (word >> 15) * 128)
        for i in range(0, 128, 4):
            data["tags"].append(sum(codes[i + j] * 4**j for j in range(4)))
        tail = []
        raw = []
        for col in range(4):
            for word in group[col::4].tolist():
                e = (word >> 7) & 255
                if 119 <= e <= 121:
                    continue
                if e == 122:
                    tail.append(6)
                elif 113 <= e <= 118:
                    tail.append(e - 113)
                else:
                    tail.append(7)
                    raw.append(e)
        word = 0
        bits = 0
        for value, width in [(v, 3) for v in tail] + [(v, 8) for v in raw]:
            word |= value << bits
            bits += width
        data["tail"] += word.to_bytes((bits + 7) // 8, "little")
        data["offsets"] += struct.pack("<I", len(data["tail"]))
    data["tail"] += bytes((-len(data["tail"])) % 4 + 4)
    result(host.token_bits(x), data)


@pytest.mark.parametrize("misses", [0, 1, 31, 32, 33, 512])
def test_scale_stream(misses):
    w = [12726 + i % 1008 + 32768 * (i % 2) for i in range(1024)]
    w[:misses] = [65535] * misses
    x = np.array(w, dtype="<u2")
    sizes = [0, 512 if misses > 32 else misses]
    sizes.append(sizes[-1])
    codes = bytearray()
    raw = bytearray()
    for start in range(0, 1024, 32):
        tile = []
        for i in range(start, start + 32):
            if i < sizes[1]:
                raw += struct.pack("<H", w[i])
                tile.append(2016 + (i if misses <= 32 else 0))
            else:
                tile.append((w[i] % 32768 - 12726) * 2 + (w[i] >> 15))
        codes += bytes(z % 256 for z in tile)
        for j in (8, 9, 10):
            codes += struct.pack(
                "<I", sum(((z >> j) & 1) << p for p, z in enumerate(tile))
            )
    result(
        host.scale_bits(x),
        {
            "codes": codes,
            "literals": raw or bytes(2),
            "offsets": struct.pack("<3I", *sizes),
        },
    )


def test_measurement_order():
    data = [(k, i, 2.0 if k == "A" else 1.0) for k, i in audit.schedule()]
    assert audit.latencies(data)["speedup"] == 2.0
    for bad in (data[:-1], data[::-1], [("A", 0, float("nan"))] + data[1:]):
        with pytest.raises(ValueError):
            audit.latencies(bad)
    with pytest.raises(ValueError):
        audit.layout({})


def test_profile_settings():
    assert audit.common.settings("microscale", "subset") == audit.common.settings(
        "channel4", "subset"
    )
