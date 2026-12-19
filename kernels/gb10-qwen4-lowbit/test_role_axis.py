"""Storage and aggregation tests for the weight-only role-axis experiment."""

import unittest

import role_axis_check as c


class TestRoleAxis(unittest.TestCase):
    def test_bytes(self):
        self.assertEqual(c.size(1024, 2048, "out", "one"), 1024 * 412)
        self.assertEqual(c.size(1024, 2048, "out", "sign"), 1024 * 670)
        self.assertEqual(c.size(2048, 512, "in", "trits"), 512 * 824)
        self.assertEqual(c.size(2048, 512, "out", "one"), 2048 * 105)

    def test_roles_and_shared_mask(self):
        rows = []
        old = []
        for name, part in (("out", "gate_up"), ("in", "down")):
            self.assertEqual(c.choose("role", part), name)
            variants = {
                c.tag("walsh", a, "one"): {
                    "bytes": 4,
                    "sse": [1, 2 if name == a else 3],
                }
                for a in c.AXES
            }
            rows.append({"part": part, "energy": [10, 20], "variants": variants})
            old.append({"values": 50, "weighted_sse": [1, 2.5]})
        d = c.total(rows, old, "walsh", "role", "one")
        self.assertEqual(d["bytes"], 264)
        self.assertEqual(d["wins_vs_w2"], 2)
        self.assertEqual(d["wins_vs_reverse"], 2)
        self.assertEqual(d["relative"], [0.1, 0.1])

    def test_weight_input_validation(self):
        prior = c.control()["rows"][0]
        row = {"layer": 0, "part": "gate_up", "expert": 19, "raw": "a" * 64}
        with self.assertRaisesRegex(ValueError, "BF16"):
            c.validate(row, prior, "gate_up", 0)


if __name__ == "__main__":
    unittest.main()
