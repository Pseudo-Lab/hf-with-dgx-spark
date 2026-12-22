import unittest

import evidence as ev
import repair_model_check as c


class Repairs(unittest.TestCase):
    def test_costs(self):
        inline = c.storage(320)
        self.assertEqual(inline["payload"], 27_979_926_776)
        self.assertEqual(inline["resident"], inline["payload"])
        self.assertLess(inline["bits"], 4)
        expanded = c.storage(2048)
        self.assertEqual(expanded["payload"], 27_976_568_056)
        self.assertEqual(expanded["resident"], 28_546_157_816)
        self.assertGreater(expanded["resident_bits"], 4)
        for k in (True, 320.0, 0, 319, 4096):
            with self.assertRaises(ValueError):
                c.storage(k)

    def test_calls(self):
        stamp = c.base.prompt.stamp
        direct = ["literal_up", "literal_down"] * 40
        row = {
            "mode": "literal",
            "decode": stamp(direct),
            "prefill": {"short": stamp(direct), "code": stamp(direct * 7)},
        }
        c.projection(row, 320)
        with self.assertRaises(ValueError):
            c.projection({**row, "decode": stamp(direct[:-1])}, 320)
        for n in c.LIMITS:
            start = f"sign128_31_fix{n}_"
            prompt = ["lane_jobs", start + "batch_up", start + "batch_down"] * 40
            row = {
                "mode": "general",
                "decode": stamp([start + "up", start + "down"] * 40),
                "prefill": {k: stamp(prompt) for k in ev.CASES},
            }
            c.projection(row, n)
            tuned = {**row, "mode": "patched"}
            with self.assertRaises(ValueError):
                c.projection(tuned, n)
            tuned["decode"] = stamp([start + "token_up", start + "token_down"] * 40)
            c.projection(tuned, n)
            with self.assertRaises(ValueError):
                c.projection({**tuned, "mode": "general"}, n)
            with self.assertRaises(ValueError):
                c.projection(row, 320 if n != 320 else 2048)

    def test_honest_grade(self):
        sample = {
            "correct": True,
            "ids_sha256": "x",
            "output_sha256": "y",
            "logits_sha256": "z",
        }
        for change in (
            {"correct": False},
            {"ids_sha256": "other"},
            {"output_sha256": "other"},
        ):
            with self.assertRaises(ValueError):
                c.compare([sample], [sample | change])


if __name__ == "__main__":
    unittest.main()
