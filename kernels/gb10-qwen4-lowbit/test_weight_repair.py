import unittest

import weight_repair_check as ck


class RepairTest(unittest.TestCase):
    def test_sample(self):
        for layer in range(40):
            i = ck.choose(layer)
            self.assertIn(i, range(256))
            for op in range(2):
                self.assertIn((i - 3 * layer - op) % 4, (2, 3))

    def test_price(self):
        self.assertEqual(ck.storage("3", 0)["payload"], 27_875_069_176)
        self.assertEqual(ck.storage("3", 14)["extra"], 101_498_880)
        self.assertLess(ck.storage("3", 14)["bpw"], 4)
        self.assertGreater(ck.storage("3", 15)["bpw"], 4)
        self.assertLess(ck.storage("2", 64)["expert_bpw"], 3)
        for b, n in (("3", True), ("4", 1), ("2", -1)):
            with self.assertRaises(ValueError):
                ck.storage(b, n)

    def test_distortion(self):
        row = {"sha256": "f" * 64, "loss": 2.0, "max": 1.0, "exact": 0}
        ck.validated(row, 2)
        for key, value in (
            ("loss", float("inf")),
            ("max", 0.5),
            ("exact", 1),
            ("sha256", "abcd"),
        ):
            with self.assertRaises(ValueError):
                ck.validated({**row, key: value}, 2)

    def test_matrix(self):
        base = {"sha256": "a" * 64, "loss": 2.0, "max": 1.0, "exact": 0}
        item = {"side": "b" * 64, **base}
        rows = [{name: dict(item) for name in ck.METHODS} for _ in ck.RANKS["3"]]
        row = {"energy": 10.0, "base": base, "words": "a" * 64, "steps": rows}
        ck.matrix("3", row, 0)
        rows[0]["pages"]["exact"] = 81
        with self.assertRaises(ValueError):
            ck.matrix("3", row, 0)
        rows[0]["pages"]["exact"] = 80
        ck.matrix("3", row, 0)
        rows.pop()
        with self.assertRaises(ValueError):
            ck.matrix("3", row, 0)


if __name__ == "__main__":
    unittest.main()
