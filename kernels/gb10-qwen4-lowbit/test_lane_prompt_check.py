"""Exercise order, launch and exact-output checks without needing a GPU."""

import unittest
from copy import deepcopy

import lane_prompt_check as v


def example(b):
    old = v.ev.read(v.OUT.parent / f"lane-model/model{b}.json")
    ref = old["passes"][1]
    data = {"anchor": old["verified"], "matrices": old["matrices"], "passes": []}
    for i, name in enumerate(v.ORDER):
        proj = [f"lane{b}5_up", f"lane{b}5_down"]
        plan = ["lane_jobs", f"lane{b}5_batch_up", f"lane{b}5_batch_down"]
        table = {
            "mode": name,
            "inputs": ref["inputs"],
            "target_bytes": ref["target_bytes"],
            "decode": v.stamp(proj * 40),
            "traces": v.ev.fingerprint(ref["traces"]),
            "answers": v.ev.fingerprint(ref["answers"]) if i < 2 else None,
            "prefill": {
                "short": v.stamp((plan if name == "grouped" else proj) * 40),
                "code": v.stamp(plan * 40 if name == "grouped" else proj * 280),
            },
            "runs": deepcopy(ref["runs"]) + deepcopy(ref["runs"]),
        }
        data["passes"].append(table)
    return deepcopy(data), old


class TestPrompts(unittest.TestCase):
    def test_summary(self):
        for b in (2, 3):
            d, ref = example(b)
            v.validate(d, ref, b)
            for vals in v.summary(d)["speedup"].values():
                self.assertEqual(vals["all_pairs"], [1.0, 1.0])
                self.assertEqual(vals["decode"], 1.0)
            for run in d["passes"][1]["runs"]:
                for x in run.values():
                    x["first_ns"] *= 2
            self.assertEqual(v.summary(d)["speedup"]["both"]["first_pairs"], [0.5, 1.0])

    def test_stream(self):
        for b in (2, 3):
            d, old = example(b)
            grouped = deepcopy(d["passes"][1]["prefill"])
            for i, x in enumerate(d["passes"]):
                x["mode"] = v.STREAM[i]
                x["prefill"] = grouped
                if i in (1, 2):
                    x["decode"] = v.stamp(
                        [f"lane{b}5_stream_up", f"lane{b}5_stream_down"] * 40
                    )
            v.validate(d, old, b, stream=True)
            self.assertEqual(
                v.summary(d, stream=True)["speedup"]["both"]["decode_pairs"], [1.0, 1.0]
            )
            with self.assertRaises(ValueError):
                v.validate(d, old, b)
            for col in ("mode", "decode"):
                obj = deepcopy(d)
                obj["passes"][1][col] = obj["passes"][0][col]
                with self.assertRaises(ValueError):
                    v.validate(obj, old, b, stream=True)

    def test_changed(self):
        d, old = example(3)
        for key in (
            "traces",
            "answers",
            "inputs",
            "prefill",
            "target_bytes",
            "decode",
            "mode",
            "runs",
        ):
            other = deepcopy(d)
            other["passes"][1][key] = [] if key == "runs" else None
            self.assertRaises(ValueError, v.validate, other, old, 3)
        d["matrices"][0]["canonical"] = "0" * 64
        self.assertRaises(ValueError, v.validate, d, old, 3)


if __name__ == "__main__":
    unittest.main()
