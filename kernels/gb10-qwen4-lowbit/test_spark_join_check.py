"""Reject a changed prefill count or a QSA choice based on one timing order."""

import unittest

import spark_http_check as study


class Joined(unittest.TestCase):
    def test_shared(self):
        correct = {
            "prompt_plan": 160,
            "job_transfer": 160,
            "shared_prompt_head": 4,
            "prompt_projection": 160,
            "prompt_qkv_z": 120,
            "prompt_cut": 120,
            "group_prefill_replay": 0,
        }
        study.verify_prompts(correct)
        for name, count in correct.items():
            for value in (float(count), count + 1):
                with self.assertRaises(ValueError):
                    study.verify_prompts(correct | {name: value})
        with self.assertRaises(ValueError):
            study.verify_prompts({})

    def test_policy(self):
        for p, q, idx in [
            (1.02, 1.01, 1),
            (1.1, 0.99, 0),
            (1, 1.05, 0),
            (0.95, 0.99, 0),
        ]:
            self.assertEqual(study.choose_qsa({"pairs": [p, q]}), study.JOINED[idx])
        for bad in ([], [1.2], [True, 1.1], [1.1, float("inf")], [0.3, 1.2, 1.7]):
            with self.assertRaises(ValueError):
                study.choose_qsa({"pairs": bad})


if __name__ == "__main__":
    unittest.main()
