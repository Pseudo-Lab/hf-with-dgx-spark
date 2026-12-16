"""Reject records that hide an offline error or use the wrong Qwen4 gate."""

import json
import sys
import unittest
from copy import deepcopy
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import check_hf_fallback as fb

sys.path.insert(0, str(fb.hub.PACKAGES / "gb10-qwen4-lowbit"))
import verify_example as card


def get(kind):
    return json.loads((fb.TARGET / (kind + ".json")).read_text())


def reject(case, data, kind):
    data.pop("verified")
    data["verified"] = fb.layer.stamp(data)
    with case.assertRaises(ValueError):
        fb.check(data, kind, card)


class TestFallback(unittest.TestCase):
    def test_policy_matrix(self):
        for variant in ("stock", "upstream"):
            old = get(variant)
            entries = old["cases"]
            self.assertEqual(len(entries), 20)
            self.assertEqual(sum(value == "invalid" for _, _, value in entries), 8)
            self.assertEqual(
                sum(value == "original" for _, _, value in entries),
                6 if variant == "upstream" else 0,
            )
            for n, (_, _, value) in enumerate(entries):
                with self.subTest(variant=variant, case=n):
                    d = deepcopy(old)
                    d["cases"][n][-1] = "missing" if value == "original" else "original"
                    reject(self, d, variant)

    def test_cache_and_retry(self):
        old = get("full")
        for path, bad in (
            (("sha256", 0), "0" * 64),
            (("commit",), fb.STOCK),
            (("runs", "cached", "launches"), 0),
            (("runs", "missing", "mapped"), 30),
            (("runs", "missing", "launches"), 960),
            (("runs", "retry", "launches"), 0),
            (("runs", "retry", "trace", "cache", "keys", "sha256"), "0" * 64),
            (("runs", "original", "trace", "ids"), "f" * 64),
            (("runs", "missing", "trace", "hidden"), "1" * 64),
        ):
            with self.subTest(path=path):
                d = deepcopy(old)
                q = d
                for k in path[:-1]:
                    q = q[k]
                q[path[-1]] = bad
                reject(self, d, "full")

    def test_order(self):
        d = get("full")
        d["runs"] = dict(reversed(d["runs"].items()))
        reject(self, d, "full")


if __name__ == "__main__":
    unittest.main()
