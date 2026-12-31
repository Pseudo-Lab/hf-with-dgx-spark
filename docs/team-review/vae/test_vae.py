"""Regression controls for the archived Qwen-Image VAE measurements."""

import copy
import unittest

from verify_vae import HERE, compare, read, summarize, timing, validate_setup


class Controls(unittest.TestCase):
    @property
    def data(self):
        return read(HERE / "measurements.json")

    def test_recomputed(self):
        result = summarize(HERE / "measurements.json")
        self.assertEqual(result, read(HERE / "summary.json"))
        self.assertEqual(result["calls"], 240)

    def test_setup(self):
        for path, value in (
            (("model", "weights"), "f" * 64),
            (("package", "commit"), "7" * 40),
            (("sources", "identity.py"), "0" * 64),
            (("versions", "diffusers"), "other"),
            (("checks", "bfloat16", "fallback"), []),
            (("tf32",), True),
        ):
            d = copy.deepcopy(self.data)
            ref = d
            for k in path[:-1]:
                ref = ref[k]
            ref[path[-1]] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                validate_setup(d)

    def test_timed_output(self):
        for r in self.data["runs"]:
            for mutation in (
                lambda row: row["blocks"][2]["calls"].pop(),
                lambda row: row["blocks"][1]["calls"][4].__setitem__(0, False),
                lambda row: row["blocks"][-1]["calls"][-1].__setitem__(1, ""),
                lambda row: row["blocks"].pop(),
            ):
                bad = copy.deepcopy(r)
                mutation(bad)
                with self.assertRaises(ValueError):
                    timing(bad, r["input"]["op"])

    def test_limits(self):
        meta = {
            "values": 1,
            "changed": 1,
            "max_abs": 3.0,
            "original_squares": 4.0,
            "direct_sse": 9.0,
            "original_sse": 1.0,
            "wrapped_sse": 4.0,
        }
        self.assertFalse(compare(meta, 1)["passed"])
        self.assertEqual(compare(meta, 1)["normalized_rmse"], 1.5)
        meta.update(changed=0)
        with self.assertRaises(ValueError):
            compare(meta, 1)


if __name__ == "__main__":
    unittest.main()
