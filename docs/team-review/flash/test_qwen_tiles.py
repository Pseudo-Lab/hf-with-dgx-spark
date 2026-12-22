"""Check counters and skip paths, including valid and malformed synthetic rows."""

import unittest
from copy import deepcopy

import qwen_check as q

HASH = "a" * 64
REF = "b" * 64


def layer():
    return {
        "layer": 3,
        "phase": "prefill",
        "keys": 4,
        "rows": 4,
        "visible": 10,
        "mask": HASH,
        "different_mask": 0,
        "tensors": dict.fromkeys("qkvy", REF),
    }


class Test(unittest.TestCase):
    def test_build(self):
        kernel = {"commit": q.BUILD, "dirty": False}
        builder = {
            "commit": "a7d7093ce2185dcc8da4c7dd11f7ed646f1f565f",
            "version": "0.19.1",
            "dirty": False,
        }
        meta = {"kernel": kernel, "kernel-builder": builder}
        q.check_build(meta)
        for tool, record in meta.items():
            for item in (
                {k: v for k, v in record.items() if k != "dirty"},
                record | {"dirty": True},
                record | {"dirty": 0},
                record | {"commit": "0" * 40},
            ):
                with self.subTest(tool=tool, item=item), self.assertRaises(ValueError):
                    q.check_build(meta | {tool: item})

    def test_skip(self):
        item = layer()
        self.assertTrue(q.record(item, 4, 0))
        item.update(visible=9, different_mask=1)
        with self.assertRaises(ValueError):
            q.record(item, 4, 0)
        del item["tensors"]
        self.assertFalse(q.record(item, 4, 0))
        item["visible"] = 11
        with self.assertRaises(ValueError):
            q.record(item, 4, 0)

    def test_decode(self):
        item = layer()
        item.update(
            rows=1,
            keys=5,
            phase="decode",
            visible=3,
            indices=HASH,
            gb10=REF,
            compact_changes=1,
            compact=HASH,
        )
        self.assertTrue(q.record(item, 4, 10))
        for key, val in (
            ("gb10", HASH),
            ("layer", 4),
            ("keys", 3),
            ("compact_changes", 0),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                q.record({**item, key: val}, 4, 10)

    def test_outputs(self):
        item = layer()
        ref = {"hash": REF, "mismatches": 0, "fp64_relative": 0.001, "max_abs": 0.0}
        trial = {
            **ref,
            "lse": HASH,
            "lse_max": 0.00001,
            "from_dao": 0,
            "requested": ref,
            "replays": [REF, REF],
            "between_modes": 0,
        }
        data = {
            "ref": ref,
            "trials": {k: deepcopy(trial) for k in q.NAMES},
            "count": 4 * 4096,
            "fp64": HASH,
            "lse64": REF,
        }
        q.inspect(data, item)
        self.assertEqual(q.aggregate([data])["methods"][q.NAMES[0]]["identical"], 1)
        other = deepcopy(data)
        other["trials"]["tile_64x32"]["lse"] = REF
        other["trials"]["tile_128x32"]["hash"] = HASH
        pairs = q.aggregate([data, other])["pairs"]
        self.assertEqual(pairs["dao_vs_64"], {"y": 2, "lse": 2})
        self.assertEqual(pairs["height"], {"y": 1, "lse": 1})
        self.assertEqual(pairs["width"], {"y": 2, "lse": 1})
        for key, value in (
            ("hash", HASH),
            ("from_dao", 1),
            ("replays", [REF, HASH]),
            ("mismatches", False),
            ("between_modes", 1),
            ("lse_max", float("nan")),
        ):
            other = deepcopy(data)
            other["trials"][q.NAMES[-1]][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                q.inspect(other, item)


if __name__ == "__main__":
    unittest.main()
