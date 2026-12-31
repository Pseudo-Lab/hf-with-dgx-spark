"""Mutation tests for gate attribution, propagation and equal-prefix counts."""

import json
import unittest

import trace_audit as audit


class Attribution(unittest.TestCase):
    def setUp(self):
        data = json.loads((audit.probe.DEFAULT / "trace.json").read_text())
        self.row = data["model"]["cases"]["code"]
        self.reference = json.loads(audit.REFERENCE.read_text())["traces"]["code"]

    def validate(self):
        audit.compare(self.row, self.reference, 847)

    def test_ok(self):
        self.validate()

    def test_missing_layer(self):
        self.row["counts"]["per_layer"].pop()
        with self.assertRaises(ValueError):
            self.validate()

    def test_misplaced_count(self):
        self.row["counts"]["prefill"]["weighted"] += 1
        with self.assertRaises(ValueError):
            self.validate()

    def test_changed_activation(self):
        self.row["counts"]["decode"]["ordered"] = 1
        with self.assertRaises(ValueError):
            self.validate()

    def test_unexplained_change(self):
        self.row["counts"]["total"]["recreated_weighted"] = 1
        with self.assertRaises(ValueError):
            self.validate()

    def test_bad_prefix(self):
        self.row["ordinary"]["same_input_steps"] -= 1
        with self.assertRaises(ValueError):
            self.validate()

    def test_ordered_cache(self):
        self.row["ordered"]["trace"]["cache"]["conv"]["sha256"] = "f" * 64
        with self.assertRaises(ValueError):
            self.validate()

    def test_ordered_logit(self):
        self.row["ordered"]["changed_logits_by_step"][0] = 1
        with self.assertRaises(ValueError):
            self.validate()

    def test_first_token_change(self):
        t = self.row["ordinary"]
        t["trace"]["output"][0] = (self.reference["output"][0] + 1) % 248320
        t["trace"]["raw_sha256"] = "a" * 64
        t["changed_logits_by_step"][0] = 2
        t["changed_ids"] = sorted({0, *t["changed_ids"]})
        t["same_input_steps"] = 1
        t["changed_logits_same_input"] = 2
        audit.check_trial(t, self.reference, False)
        t["changed_logits_same_input"] += 1
        with self.assertRaises(ValueError):
            audit.check_trial(t, self.reference, False)


if __name__ == "__main__":
    unittest.main()
