"""Reject a mixed W3 graph, different state schedule or missing gather."""

import unittest

import vector_w3_check as c


class VectorW3(unittest.TestCase):
    def test_setup(self):
        for key in c.ORDER[:2]:
            ops = c.layout(key)
            arm = {
                "experts": ops,
                "policy": key,
                "setup_ns": 10,
                "extra_bytes": 4 + 30 * 3 * 8 * 32 * 260 * 4,
                "delta_grid": {"batch_delta16": 30},
            }
            c.setup(arm, key)
            for change in (
                {"experts": ops[1:]},
                {"experts": ops[::-1]},
                {"policy": "bad"},
                {"delta_grid": {}},
                {"extra_bytes": 0},
            ):
                with self.assertRaises(ValueError):
                    c.setup(arm | change, key)
        self.assertEqual(c.layout("vectors").count("gather_vectors"), 40)
        with self.assertRaises(ValueError):
            c.layout("wrong")


if __name__ == "__main__":
    unittest.main()
