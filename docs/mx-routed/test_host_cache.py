"""Check the narrowly defined header canonicalization without importing torch."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from host_cache import shared_weights


class Cache(unittest.TestCase):
    @staticmethod
    def record(metadata):
        data = {
            "__metadata__": metadata,
            "x": {"dtype": "U8", "shape": [4], "data_offsets": [0, 4]},
        }
        body = json.dumps(data, separators=(",", ":")).encode()
        body += b" " * (-len(body) % 8)
        return len(body).to_bytes(8, "little") + body + bytes([0, 1, 2, 3])

    def test_key_order_only(self):
        a = self.record({"format": "pt", "layout": "v"})
        b = self.record({"layout": "v", "format": "pt"})
        self.assertNotEqual(a, b)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "tiny.safetensors"
            gold = hashlib.sha256(a).hexdigest()
            for raw in (a, b):
                p.write_bytes(raw)
                self.assertEqual(shared_weights(p), gold)
                for changed in (
                    raw[:-1],
                    raw[:-1] + b"\0",
                    raw.replace(b'"pt"', b'"tf"'),
                    raw.replace(b'"U8"', b'"I8"'),
                ):
                    p.write_bytes(changed)
                    self.assertNotEqual(shared_weights(p), gold)
            for raw in (
                b"",
                (2**20).to_bytes(8, "little"),
                self.record({"format": "pt", "extra": "v"}),
            ):
                p.write_bytes(raw)
                with self.assertRaises(ValueError):
                    shared_weights(p)


if __name__ == "__main__":
    unittest.main()
