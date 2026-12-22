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

    def test_storage_and_rate(self):
        rows = {r["key"]: r for r in self.dataset["runs"]}
        for name, memory in (("sign1283", 480), ("sign1282", 4320), ("same2", 5760)):
            profile = rows[name]["compare"]
            self.assertEqual(profile["saved"], memory * 2**20)
            self.assertEqual(profile["profiles"]["both"]["all"][1], rows[name]["all"])
        self.assertAlmostEqual(
            rows["sign1283"]["repeat"]["profiles"]["both"]["all"][2], 0.9837757981057282
        )
        source = table.read("sign128-model/summary3")
        for path, value in (
            (("storage", "wide3", "bytes"), 0),
            (("speedup", "both", "all"), 1.0),
            (("speedup", "code", "decode_pairs"), [0.5, 0.6]),
            (("rates", "packed3", "short", "decode"), float("nan")),
        ):
            sample = copy.deepcopy(source)
            pointer = sample
            for step in path[:-1]:
                pointer = pointer[step]
            pointer[path[-1]] = value
            with self.assertRaises(ValueError):
                table.comparison(sample, 3)

    def test_controls(self):
        for key, target in (
            ("sign1283", (31, 17, 161, 0)),
            ("walsh1283", (21, 21, 155, 0)),
            ("cross1283", (28, 16, 158, 0)),
            ("cross1282", (37, 22, 146, 0)),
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

    def test_ple(self):
        runs = {r["key"]: r for r in table.collect(extended=True)["runs"]}
        mix2, mix3 = (runs[k] for k in ("mix2", "mix3"))
        self.assertLess(mix2["bytes"], mix3["bytes"])
        self.assertEqual(runs["cross2"]["width"], runs["cross1282"]["width"])
        self.assertLess(runs["cross2"]["bytes"], runs["cross1282"]["bytes"])
        self.assertEqual(mix2["pack_label"], "20·23비트")
        self.assertEqual(mix2["width"], (8 * 20 + 32 * 23) / (40 * 8))
        self.assertEqual(
            [sum(r[2] for r in v["rows"]) for v in (mix2, mix3)], [329, 325]
        )
        pairs = list(zip(mix2["rows"], mix3["rows"], strict=True))
        self.assertEqual(sum(x[0] == y[0] for x, y in pairs), 208)
        self.assertEqual(sum(x[2] != y[2] for x, y in pairs), 48)
        d = table.read("mix23-model/summary")
        model = table.read("mix23-model/mix2")
        for key, value in (
            ("bits", 3),
            ("arm", "cross2"),
            ("shards", table.read("mix23-model/mix3")["shards"]),
            ("assignment", ["cross128"] * 40),
        ):
            with self.subTest(field=key), self.assertRaises(ValueError):
                table.mixed_data(
                    "mix2", model | {key: value}, d["models"]["mix2"], d["runs"]["mix2"]
                )

    def test_corrected_costs(self):
        runs = table.collect(extended=True)["runs"]
        self.assertEqual(runs[:13], self.dataset["runs"])
        rows = {d["key"]: d for d in runs}
        ref = runs[0]["rows"]
        for budget, stored, resident, gained, lost, ratio in (
            (320, 27_979_926_776, 27_979_926_776, 18, 22, 1.0188343525812347),
            (2048, 27_976_568_056, 28_546_157_816, 28, 22, 1.0214839285965822),
        ):
            row = rows[f"repair{budget}"]
            self.assertTrue(row["corrected"])
            self.assertEqual(row["bytes"], stored)
            self.assertEqual(row["resident"], resident)
            self.assertLessEqual(stored * 8, 4 * table.PARAMETERS)
            self.assertEqual(resident * 8 <= 4 * table.PARAMETERS, budget == 320)
            comp = row["compare"]
            self.assertEqual(comp["saved"], 0)
            self.assertAlmostEqual(comp["profiles"]["both"]["all"][2], ratio)
            samples = list(zip(ref, row["rows"], strict=True))
            self.assertEqual(sum(x[0] == y[0] for x, y in samples), 156)
            self.assertEqual(sum(x[1] == y[1] for x, y in samples), 0)
            self.assertEqual(sum(y[2] and not x[2] for x, y in samples), gained)
            self.assertEqual(sum(x[2] and not y[2] for x, y in samples), lost)

    def test_corrected_controls(self):
        data = table.read("repair-model/table-2048")
        gold = table.read("repair-model/literal-2048")
        study = table.read("repair-model/summary")["studies"]["2048"]
        for i, keys, value in [
            (2, ("answer_ledger",), ""),
            (2, ("size", "resident"), study["size"]["payload"]),
            (2, ("size", "payload"), 1),
            (2, ("dispatch", "rates", "general", "both", "all"), 0.0),
            (0, ("passes", 2, "mode"), "general"),
            (0, ("passes", 1, "traces"), []),
            (1, ("passes", 0, "answers", 0, "index"), 7),
        ]:
            with self.subTest(keys=keys):
                args = copy.deepcopy([data, gold, study])
                node = args[i]
                for key in keys[:-1]:
                    node = node[key]
                node[keys[-1]] = value
                with self.assertRaises(ValueError):
                    table.repair_data(2048, *args)
        for run in (data["passes"][2], gold["passes"][0]):
            run["answers"][:2] = run["answers"][:2][::-1]
        with self.assertRaisesRegex(ValueError, "output or order"):
            table.repair_data(2048, data, gold, study)

    def test_math_pairing(self):
        changed = copy.deepcopy(self.ref)
        changed[-1]["row"] = 9_999_999
        with self.assertRaisesRegex(ValueError, "Unpaired"):
            table.base_rows(changed)


if __name__ == "__main__":
    unittest.main()
