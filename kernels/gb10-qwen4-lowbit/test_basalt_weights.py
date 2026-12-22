"""Check the pinned shard reader without a model, network, or CUDA."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import basalt_weights as w


class Reader(unittest.TestCase):
    def test_stream(self):
        meta = {
            "model.language_model.a": {
                "shape": [2, 2],
                "dtype": "BF16",
                "data_offsets": [8, 16],
            },
            "mtp.b": {"shape": [1], "dtype": "I64", "data_offsets": [0, 8]},
            "__metadata__": {"format": "pt"},
        }

        def header():
            b = json.dumps(meta).encode()
            return len(b).to_bytes(8, "little") + b

        def digest(b):
            return hashlib.sha256(b).hexdigest()

        raw = bytes(range(16))
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "x"
            data = header() + raw
            f.write_bytes(data)
            self.assertEqual(
                w.scan(f, digest(data)),
                {
                    "model.language_model.a": ["BF16", [2, 2], digest(raw[8:])],
                    "mtp.b": ["I64", [1], digest(raw[:8])],
                },
            )
            self.assertRaises(ValueError, w.scan, f, digest(raw))
            for malformed in (data[:-1], data + b"0", b"", b"\xff" * 8):
                f.write_bytes(malformed)
                self.assertRaises(ValueError, w.scan, f, digest(malformed))
            for field, value in (
                ("dtype", "F16"),
                ("shape", [1, 2]),
                ("shape", [False]),
                ("data_offsets", [9, 17]),
            ):
                t = meta["model.language_model.a"]
                old = t[field]
                t[field] = value
                data = header() + raw
                f.write_bytes(data)
                self.assertRaises(ValueError, w.scan, f, digest(data))
                t[field] = old

    def test_families(self):
        for name, group in (
            ("lm_head.weight", "text"),
            ("model.language_model.layers", "text"),
            ("model.visual.a", "vision"),
            ("mtp.layers.0", "mtp"),
        ):
            self.assertEqual(w.group(name), group)
        self.assertRaises(ValueError, w.group, "unknown")
        self.assertRaises(ValueError, w.manifest, {})


if __name__ == "__main__":
    unittest.main()
