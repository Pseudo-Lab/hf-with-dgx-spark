"""Adversarial checks for the five new matched-weight comparisons."""

import unittest
from copy import deepcopy

import quant_choices as panel
import quant_family as study


class NewLayouts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset = panel.collect(extended=True, include_packets=True)

    def test_complete_sensitivity(self):
        data = self.dataset
        a, b = study.audit(data), study.expanded(data)
        self.assertEqual((a["tests"], b["tests"]), (17, 22))
        self.assertEqual(len(data["runs"]), 23)
        self.assertEqual(a, panel.read("../quant-family"))
        self.assertEqual(b, panel.read("../quant-expanded"))
        for key, old in a["effects"].items():
            updated = b["effects"][key]
            self.assertGreaterEqual(updated["holm"], old["holm"])
            self.assertEqual(updated, old | {"holm": updated["holm"]})

    def test_missing_or_repeated_target(self):
        data = self.dataset
        for rows in (data["runs"][:-1], data["runs"] + data["runs"][-1:]):
            with self.assertRaises(ValueError):
                study.expanded(data | {"runs": rows})

    def test_packed_inventory(self):
        records = {r["key"]: r for r in self.dataset["runs"]}
        self.assertEqual(records["packet2"]["bytes"], 20_986_490_744)
        self.assertEqual(records["packet3"]["bytes"], 23_546_548_216)
        self.assertEqual(records["matrix84"]["bytes"], records["packet2"]["bytes"])
        self.assertEqual(records["stripe84"]["bytes"], 20_986_736_504)
        self.assertLess(records["dual84"]["bytes"], records["stripe84"]["bytes"])
        for key, (_, path, left) in panel.PACKETS.items():
            row = records[key]
            self.assertEqual(row["layout"], left)
            self.assertEqual(row["path"], path)
            self.assertEqual(len(row["rows"]), 450)
            self.assertEqual(row["compare"]["saved"] == 0, left != "wide2")
            self.assertEqual(8 * row["bytes"] <= 3 * panel.PARAMETERS, key != "packet3")

    def test_same_edit_on_both_paths(self):
        for key, (_, path, _) in panel.PACKETS.items():
            raw = panel.read(path)
            summary = panel.read(path.split("/")[0] + "/summary")
            for run in raw["passes"][:2]:
                row = run["answers"][0]["result"]
                row["correct"] = not row["correct"]
            with (
                self.subTest(key=key),
                self.assertRaisesRegex(ValueError, "fingerprint"),
            ):
                panel.packet_data(key, raw, summary)

    def test_perturbations(self):
        for key, (_, path, _) in panel.PACKETS.items():
            a = panel.read(path)
            summary = panel.read(path.split("/")[0] + "/summary")
            panel.packet_data(key, a, summary)
            for change in (
                lambda d: d.update(arm="packet1"),
                lambda d: d.update(verified="f" * 64),
                lambda d: d["passes"].pop(),
                lambda d: d["passes"][0]["answers"][0]["result"].update(length=999),
                lambda d: d["passes"][1]["answers"][-1].update(cache={}),
                lambda d: d["passes"][-1].update(traces={}),
                lambda d: d["passes"][0].update(bytes=0),
                lambda d: d["passes"][2].update(answers=[]),
            ):
                bad = deepcopy(a)
                change(bad)
                with self.subTest(key=key), self.assertRaises(ValueError):
                    panel.packet_data(key, bad, summary)


if __name__ == "__main__":
    unittest.main()
