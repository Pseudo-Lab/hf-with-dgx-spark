"""Test interventional masks, endpoints and exact bit verification offline."""

import unittest

import arithmetic_swap_check as s


class TestSwaps(unittest.TestCase):
    def test_order(self):
        same = sum(1 << j for j in (1, 4, 66))
        order = s.masks(same)
        self.assertEqual(order[:4], tuple(map(s.label, (0, s.ALL, same, s.ALL ^ same))))
        self.assertEqual(len(set(order)), len(order))
        self.assertTrue(all(s.label(s.ALL ^ int(x, 16)) in order for x in order))
        self.assertTrue(all(s.label(1 << i) in order for i in range(80)))
        self.assertTrue(all(s.label(3 << (2 * i)) in order for i in range(40)))
        for bad in (-1, 1 << 80, False):
            with self.assertRaises(ValueError):
                s.label(bad)

    def test_contrast(self):
        rows = {}
        for k in s.masks():
            idx = 6 if int(k, 16) & (1 << 27) else 4
            digits = [0.0] * 10
            digits[idx] = 1.0
            rows[k] = {
                "id": 15 + idx,
                "digits": digits,
                "score": 1.0,
                "digest": "b" * 64,
            }
            s.validate(rows[k])
        result = s.contrast(rows, 0, s.ALL)
        self.assertEqual(result["flips"], ["13.down"])
        self.assertEqual(result["layer_flips"], ["13"])
        self.assertEqual(result["six"], result["flips"])
        self.assertEqual(result["paths"], [[["13.down", 21]]] * 2)
        self.assertEqual(s.contrast(rows, s.ALL, 0)["paths"], [[["13.down", 19]]] * 2)

    def test_digit_checks(self):
        good = {
            "id": 19,
            "score": 2.0,
            "digits": [-0.0] * 4 + [2.0] * 6,
            "digest": "a" * 64,
        }
        s.validate(good)
        ref = {"ids": [19], "first": 2.0, "digits": good["digits"]}
        s.endpoint(good, ref)
        with self.assertRaises(ValueError):
            s.endpoint(good, ref | {"digits": [0.0] * 4 + [2.0] * 6})
        for mutation in (
            {"id": 21},
            {"id": 25},
            {"score": 1.0},
            {"digits": [0.0]},
            {"digest": "xyz"},
        ):
            with self.assertRaises(ValueError):
                s.validate(good | mutation)


if __name__ == "__main__":
    unittest.main()
