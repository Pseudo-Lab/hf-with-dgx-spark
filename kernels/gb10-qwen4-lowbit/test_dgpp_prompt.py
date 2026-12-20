"""Reject mismatched prompt kernels, cohorts, warmups and stream gaps."""

import copy
import unittest

import dgpp_prompt_check as check
import test_dgpp_http as fixtures


class PromptTest(unittest.TestCase):
    def test_jobs(self):
        w3, dense = check.http.PROFILES
        self.assertEqual(check.plan(w3, "shared8"), (8, "chunk"))
        self.assertEqual(check.plan(dense, "shared8"), (8, "bf16-chunk"))
        self.assertEqual(
            check.jobs(dense, "shared4"),
            {
                "prompt_projection": 80,
                "prompt_qkv_z": 60,
                "prompt_cut": 60,
                "prompt_chunk": 60,
            },
        )
        self.assertEqual(check.jobs(w3, "shared8")["prompt_chunk"], 30)
        self.assertNotIn("prompt_chunk", check.jobs(w3, "cut8"))
        self.assertEqual(check.jobs(w3, "group8"), {})
        for profile, name in (("other", "shared8"), (dense, "cut3"), (w3, "chunk")):
            with self.assertRaises(ValueError):
                check.plan(profile, name)

    def test_timings(self):
        for p in check.http.PROFILES:
            d = {
                "plans": [
                    {
                        "name": name,
                        "order": i,
                        "calls": check.jobs(p, name),
                        "ns": [
                            int(x * 1e6) for x in ([1, 2, 3] if i == 0 else [4, 5, 6])
                        ],
                    }
                    for name in check.plans(p)
                    for i in (0, 1)
                ]
            }
            result = check.check_plans(d, p)
            self.assertEqual(
                result["base"], {"median_ms": 3.5, "fastest_ms": 1, "slowest_ms": 6}
            )
            for k, v in (
                ("name", "shared4"),
                ("order", 0),
                ("ns", [1, 1, 0]),
                ("calls", {}),
            ):
                copyd = copy.deepcopy(d)
                copyd["plans"][-1][k] = v
                with self.assertRaises(ValueError):
                    check.check_plans(copyd, p)

    def test_stream(self):
        fixture = fixtures.HTTP()
        fixture.setUp()
        rows = []
        for j, (name, index) in enumerate(check.WARM + check.ORDER):
            sample = fixture.make(index)
            sample["wall"] = (7 if j < 3 else 2 if name == "base" else 1) * 10**9
            for i, c in enumerate(sample["clients"]):
                c["chunks"] = (
                    [1_000_000, 6_000_000] if i < 4 else [3_000_000, 4_000_000]
                )
            rows.append({"name": name, "sample": sample})
        result = check.stream_metrics(rows, fixture.old)
        self.assertEqual([r["tok_s"] for r in result.values()], [1024, 2048, 2048])
        self.assertEqual(result["shared4"]["front_gap_ms"], 5)
        self.assertEqual(result["shared8"]["second_ms"], 5)
        self.assertEqual(result["shared4"]["wins"], 4)
        self.assertEqual(result["base"]["paired"], [1] * 4)
        for i in (0, 4, -1):
            wrong = copy.deepcopy(rows)
            wrong[i]["sample"]["clients"][0]["chunks"].reverse()
            with self.assertRaises(ValueError):
                check.stream_metrics(wrong, fixture.old)
        with self.assertRaises(ValueError):
            check.stream_metrics(rows[:-1], fixture.old)
        with self.assertRaises(ValueError):
            check.stream_metrics(rows[::-1], fixture.old)


if __name__ == "__main__":
    unittest.main()
