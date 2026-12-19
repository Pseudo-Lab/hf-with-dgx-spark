"""A header reorder is benign. A changed payload, layout or run order is not."""

import json
import struct
import tempfile
import unittest
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

import expert_fit_check as run
import expert_payload as payload


def blob(header, value=b"\x00\x80\x08"):
    d = json.dumps(header).encode()
    return struct.pack("<Q", len(d)) + d + value


def inspect(data, digest=None):
    with tempfile.TemporaryDirectory() as folder:
        p = Path(folder) / "sample.safetensors"
        p.write_bytes(data)
        return payload.from_file(
            p,
            {
                "file_bytes": len(data),
                "portable_bytes": 3,
                "cache": digest or sha256(data).hexdigest(),
            },
        )


class Conversion(unittest.TestCase):
    def test_contents(self):
        header = {
            "__metadata__": {"format": "example"},
            "a": {"dtype": "BF16", "shape": [1], "data_offsets": [0, 2]},
            "b": {"dtype": "I8", "shape": [], "data_offsets": [2, 3]},
            "empty": {"dtype": "F16", "shape": [0, 2], "data_offsets": [0, 0]},
        }
        a = inspect(blob(header))
        b = inspect(blob(dict(reversed(header.items()))))
        self.assertEqual(a, b)
        self.assertEqual(a["n"], 3)
        self.assertEqual(a["bytes"], 3)
        self.assertNotEqual(a, inspect(blob(header, b"\x00\x00\x08")))
        swap = deepcopy(header)
        swap["a"]["shape"] = [1, 1]
        self.assertNotEqual(a, inspect(blob(swap)))
        for offsets in ([1, 2], [0, 3], [0, 4], [0, 1]):
            bad = deepcopy(header)
            bad["a"]["data_offsets"] = offsets
            with self.assertRaises(ValueError):
                inspect(blob(bad))
        with self.assertRaises(ValueError):
            inspect(blob(header), "f" * 64)
        with self.assertRaises(ValueError):
            payload.unique([("a", 1), ("a", 2)])

    def test_calls(self):
        self.assertEqual(
            run.expected(1360, "B"),
            {
                "survivor_cyc3": 10896,
                "survivor_ple3": 2568,
                "panel_fit3": 10896,
                "panel_rank3": 5440,
            },
        )
        self.assertEqual(run.expected(442, "B")["panel_fit3"], 3552)
        self.assertEqual(run.expected(442, "B")["panel_rank3"], 1768)
        self.assertEqual(run.expected(442, "A"), {})
        with self.assertRaises(ValueError):
            run.expected(0, "A")

    def test_orders(self):
        for order in run.ORDERS.values():
            rows = [
                {"arm": k, "ns": 2 if k == "A" else 1, "allocated": 2, "reserved": 3}
                for k in order
            ]
            result = run.paired(rows, order)
            self.assertEqual(result["combined"]["speedup"], 2)
            self.assertEqual([p["speedup"] for p in result["pairs"]], [2, 2])
            self.assertEqual(result["combined"]["saved_ns"], 2)
            for bad in (rows[:-1], rows[1:] + rows[:1]):
                with self.assertRaises(ValueError):
                    run.paired(bad, order)
            rows[-1]["ns"] = False
            with self.assertRaises(ValueError):
                run.paired(rows, order)


if __name__ == "__main__":
    unittest.main()
