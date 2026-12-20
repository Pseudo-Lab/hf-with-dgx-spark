"""Guard against off-by-one item pairing and equality inferred from scores."""

import copy
import unittest

import quant_choices as table


class PairedRows(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset = table.collect()
        cls.items = {r["key"]: r["rows"] for r in cls.dataset["runs"]}
        cls.ref = table.read("holdout/reference")["results"]

    def test_controls(self):
        for key, target in (
            ("sign1283", (31, 17, 161, 0)),
            ("walsh1283", (21, 21, 155, 0)),
            ("ref", (0, 0, 450, 450)),
        ):
            a = self.items["ref"]
            b = self.items[key]
            pairs = list(zip(a, b, strict=True))
            self.assertEqual(
                (
                    sum(x[2] < y[2] for x, y in pairs),
                    sum(x[2] > y[2] for x, y in pairs),
                    sum(x[0] == y[0] for x, y in pairs),
                    sum(x[1] == y[1] for x, y in pairs),
                ),
                target,
            )

    def test_item_mismatch(self):
        for field, value in (
            ("row", -1),
            ("subject", "other"),
            ("ids_sha256", "a" * 64),
            ("logits_sha256", None),
        ):
            changed = copy.deepcopy(self.ref)
            changed[227][field] = value
            with self.assertRaises(ValueError):
                table.encode(self.ref, changed, [({}, {}) for _ in self.ref])

    def test_same_output_wrong_metadata(self):
        registry = [({}, {}) for _ in self.ref]
        table.encode(self.ref, self.ref, registry)
        for field in ("correct", "eos"):
            changed = copy.deepcopy(self.ref)
            changed[-1][field] = not changed[-1][field]
            with self.assertRaisesRegex(ValueError, "Different scoring"):
                table.encode(self.ref, changed, registry)

    def test_logit_independent(self):
        registry = [({}, {}) for _ in self.ref]
        table.encode(self.ref, self.ref, registry)
        changed = copy.deepcopy(self.ref)
        changed[0]["logits_sha256"] = "0" * 64
        row = table.encode(self.ref, changed, registry)[0]
        self.assertEqual(row[:2], [0, 1])

    def test_math_pairing(self):
        changed = copy.deepcopy(self.ref)
        changed[-1]["row"] = 9_999_999
        with self.assertRaisesRegex(ValueError, "Unpaired"):
            table.base_rows(changed)


if __name__ == "__main__":
    unittest.main()
