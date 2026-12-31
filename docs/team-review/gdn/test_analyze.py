"""CPU-only evidence validation, including independent negative controls."""

import json
import unittest
from copy import deepcopy
from pathlib import Path

from analyze import NAMES, summary, validate

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"


class TestMeasurements(unittest.TestCase):
    def test_audit(self):
        data = summary(RESULTS, None)
        self.assertEqual(data, json.loads((RESULTS / "summary.json").read_text()))
        self.assertEqual(data["order"], list(NAMES))
        self.assertEqual(set(data["timings"]), {"512", "2048", "8192", "forced16"})

    def test_mixed_or_damaged(self):
        for name in NAMES:
            arm = name.split("-")[0]
            src = json.loads((RESULTS / (name + ".json")).read_text())
            validate(src, arm)
            other = "fla" if arm == "atlas" else "atlas"
            with self.assertRaises(ValueError):
                validate(src, other)
            for n, change in enumerate(
                (
                    lambda d: d["samples"][0]["ns"].pop(),
                    lambda d: d.update(artifacts="0" * 64),
                    lambda d: d["samples"][0].update(input="a" * 64),
                    lambda d: d["versions"].update(transformers="other"),
                    lambda d: d["samples"][1].update(trace={}),
                    lambda d: d["samples"][2]["ns"].__setitem__(0, 0),
                    lambda d: d.update(release_sources={}),
                    lambda d: d.update(merged=False),
                    lambda d: d.update(adapter_tensors=398),
                    lambda d: d["parameters"].update(elements=0),
                    lambda d: d["samples"][0]["hashes"].pop(),
                    lambda d: d["samples"][1].update(trace_sha256="0"),
                    lambda d: d["mapping"].update(mapped="a" * 40),
                    lambda d: d["sources"].update({"calls.py": "0" * 64}),
                    lambda d: d["cache"][4]["layers"].__setitem__(31, 515),
                    lambda d: d["cache"][2].update(trace={}),
                    lambda d: d["decisions"][0].update(p=[0.0, 0.0]),
                    lambda d: d["decode"].update(steps=17),
                    lambda d: d["decode"]["ns"].__setitem__(2, True),
                    lambda d: d["decode"].update(trace=d["cache"][1]["trace"]),
                    lambda d: d["decisions"][0].update(length=1),
                    lambda d: d["decisions"][1].update(trace={}),
                    lambda d: d["decode"].update(suffix="3" * 64),
                    lambda d: d["greedy"].pop(),
                )
            ):
                with self.subTest(arm=name, control=n):
                    changed = deepcopy(src)
                    change(changed)
                    with self.assertRaises(ValueError):
                        validate(changed, arm)


if __name__ == "__main__":
    unittest.main()
