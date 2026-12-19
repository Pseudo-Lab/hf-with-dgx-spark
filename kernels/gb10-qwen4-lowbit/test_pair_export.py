"""Check the input boundaries, matrix order, and both canonical digests."""

import io
import json
import struct
import unittest
from copy import deepcopy

import pair_export as p


class CPUProof(unittest.TestCase):
    def test_extent(self):
        def header(lo=4, hi=16, dtype="BF16"):
            b = json.dumps(
                {
                    "expert": {
                        "shape": [1, 2, 3],
                        "dtype": dtype,
                        "data_offsets": [lo, hi],
                    }
                }
            ).encode()
            return io.BytesIO(struct.pack("<Q", len(b)) + b + b"...." + b"x" * 12)

        f = header()
        self.assertEqual(p.location(f, "expert", (1, 2, 3)), 12)
        self.assertEqual(f.read(), b"x" * 12)
        for x in (header(-2, 10), header(4, 12), header(dtype="F16")):
            self.assertRaises(ValueError, p.location, x, "expert", (1, 2, 3))
        self.assertRaises(ValueError, p.location, header(), "expert", (1, 3, 2))

    def test_all(self):
        gpu = {"2": [], "3": []}
        raw = []
        for i in range(80):
            side = list(p.lane.SHAPES)[i % 2]
            m, k = p.lane.SHAPES[side]
            r = {"layer": i // 2, "side": side, "input": f"{i:064x}"}
            words = {b: f"{i + int(b) * 80:064x}" for b in p.BITS}
            raw.append({**r, "weights": 256 * m * k, "words": words})
            for key, rows in gpu.items():
                rows.append({**r, "canonical": words[key]})
        self.assertEqual(p.compare(raw, gpu), 32212254720)
        for key in gpu:
            for field, bad in (
                ("canonical", "f" * 64),
                ("layer", -1),
                ("input", "2" * 64),
                ("side", "bad"),
            ):
                altered = deepcopy(gpu)
                altered[key][-1][field] = bad
                self.assertRaises(ValueError, p.compare, raw, altered)
        self.assertRaises(ValueError, p.compare, raw[:-1], gpu)
        self.assertRaises(ValueError, p.compare, raw, {"2": gpu["2"]})
        raw[1]["words"]["2"] = raw[0]["words"]["2"]
        gpu["2"][1]["canonical"] = raw[0]["words"]["2"]
        self.assertRaises(ValueError, p.compare, raw, gpu)


if __name__ == "__main__":
    unittest.main()
