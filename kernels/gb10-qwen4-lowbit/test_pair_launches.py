"""Run on CPU with the model dependencies to exercise the actual event filter."""

import unittest

import lane_prompt_check as prompt
import pair_model_run as driver


class TestPairLaunches(unittest.TestCase):
    def test_dependent_paths(self):
        for prefix in (
            "radix84",
            "stripe84",
            "dual84",
            "quint84",
        ):
            variants = ("", "token", "batch")
            if prefix == "quint84":
                variants += ("pair8",)
            for mode in variants:
                with self.subTest(prefix=prefix, mode=mode):
                    name = f"{prefix}_{mode}_" if mode else f"{prefix}_"
                    jobs = ["lane_jobs"] if mode == "batch" else []
                    layer = jobs + [name + "up", name + "down"]
                    expected = prompt.stamp(layer * 40)
                    actual = ["router", *layer, "residual"] * 40
                    self.assertEqual(driver.stamp(actual), expected)
                    self.assertNotEqual(driver.stamp(actual[:-2]), expected)
                    self.assertNotEqual(driver.stamp(actual + layer), expected)
                    actual[-3], actual[-2] = actual[-2], actual[-3]
                    self.assertNotEqual(driver.stamp(actual), expected)

    def test_families_are_distinct(self):
        reference = ["quint84_token_up", "quint84_token_down"] * 40
        for name in ("quint84_pair8_up", "dual84_token_up", "stripe84_token_up"):
            with self.subTest(name=name):
                self.assertNotEqual(
                    driver.stamp([name, *reference[1:]]), prompt.stamp(reference)
                )


if __name__ == "__main__":
    unittest.main()
