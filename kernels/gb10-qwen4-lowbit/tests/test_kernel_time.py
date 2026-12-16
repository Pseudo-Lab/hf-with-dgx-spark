"""Offline failure tests using the same trace windows as the report."""

import json
import unittest

import kernel_time_check as k
from kernel_time_chart import render


class Profile(unittest.TestCase):
    def setUp(self):
        self.data = json.loads((k.OUT / "kernel-time.json").read_bytes())
        self.focus = self.data["profiles"]["mtp7"]["cases"]["short"]

    def test_complete(self):
        rows = k.check(self.data)
        self.assertEqual(len(rows), 8)
        self.assertEqual(render(rows), (k.OUT / "kernel-time.svg").read_text())

    def test_bad_duration(self):
        self.focus["prefill"]["kernel_ns"] += 1
        with self.assertRaisesRegex(ValueError, "totals"):
            k.check(self.data)

    def test_bad_call_mix(self):
        names = self.focus["decode"]["by_name"]
        names["attn_out_d4"][0] += 1
        names["attn_out_d6"][0] -= 1
        with self.assertRaisesRegex(ValueError, "verification"):
            k.check(self.data)

    def test_incomplete_generation(self):
        self.focus["decisions"][2][:] = [0] * len(self.focus["decisions"][2])
        with self.assertRaisesRegex(ValueError, "length"):
            k.check(self.data)

    def test_incorrect_ids(self):
        self.focus["prefill"]["ids"] = self.focus["decode"]["plan"]
        with self.assertRaisesRegex(ValueError, "trajectory"):
            k.check(self.data)

    def test_short_schedule(self):
        names = self.focus["prefill"]["by_name"]
        names["exp_long_down"][0] -= 1
        names["exp_mid_down"][0] += 1
        with self.assertRaisesRegex(ValueError, "prefill coverage"):
            k.check(self.data)


if __name__ == "__main__":
    unittest.main()
