"""The nested codec must account for each prefix, not only the largest plane."""

import copy
import unittest

import progressive_fit as fit


class Progressive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = fit.ev.read(fit.OUT / "fit.json")
        cls.stats = fit.audit(cls.data)

    def test_bytes(self):
        joint = self.stats["joint"]
        self.assertEqual(joint["single_payload"], 3276800)
        self.assertEqual(joint["table_bytes"], 448)
        separate = sum(
            self.stats[n]["single_payload"] for n in ("two", "three", "four")
        )
        self.assertEqual(separate, 7372800)
        for width, item in joint["widths"].items():
            self.assertEqual(item["bytes"] * 8, fit.COUNT * int(width))

    def test_forged_prefix(self):
        for part in (
            "missing",
            "extra",
            "scale",
            "weight",
            "bytes",
            "unchecked",
            "malformed",
        ):
            d = copy.deepcopy(self.data)
            p = d["modes"]["joint"]
            if part == "missing":
                del p["books"]["2"]
            elif part == "extra":
                p["held"].append(p["held"][0])
            elif part == "scale":
                p["books"]["2"][5][1] = 0x7FC0
            elif part == "weight":
                p["weight"] = [0, 0, 1]
            elif part == "bytes":
                p["replay"]["3"][0] = p["replay"]["4"][0]
            elif part == "unchecked":
                p["replay"]["2"][2] = "1" * 64
            else:
                p["held"][0][2][2] = float("nan")
            with self.subTest(part=part), self.assertRaises(ValueError):
                fit.audit(d)


if __name__ == "__main__":
    unittest.main()
