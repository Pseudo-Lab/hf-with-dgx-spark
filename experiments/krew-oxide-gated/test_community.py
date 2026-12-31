"""Mutation tests for the full model and local RMSNorm builds."""

import json
import unittest

import community_audit as check
import community_probe as study
from community import migrate


class Integration(unittest.TestCase):
    def setUp(self):
        data = study.DEFAULT
        self.old, self.new, self.model = (
            json.loads((data / (name + ".json")).read_text())
            for name in ("old", "new", "model")
        )
        self.target = json.loads(study.CONTROL.read_text())["runs"]["original"]["trace"]

    def compare(self):
        return check.compare(
            self.old, self.new, self.model, self.old["sources"], self.target
        )

    def test_records(self):
        self.assertGreater(self.compare()["elements"], 0)

    def test_edited_library(self):
        self.new["library"] = self.old["library"]
        with self.assertRaises(ValueError):
            self.compare()

    def test_guard_after_restamp(self):
        self.new["operator"]["guards"] -= 1
        self.new.pop("verified")
        self.new["verified"] = study.layer.stamp(self.new)
        with self.assertRaisesRegex(ValueError, "coverage"):
            self.compare()

    def test_changed_layer(self):
        self.model["model"]["mapped"]["version"]["trace"]["hidden"] = "1" * 64
        self.model.pop("verified")
        self.model["verified"] = study.layer.stamp(self.model)
        with self.assertRaisesRegex(ValueError, "layer"):
            self.compare()

    def test_changed_ordinary_output(self):
        self.old["operator"]["samples"][0]["ordinary"] = "d" * 64
        self.old.pop("verified")
        self.old["verified"] = study.layer.stamp(self.old)
        with self.assertRaisesRegex(ValueError, "ordinary"):
            self.compare()

    def test_wrong_dependencies(self):
        with self.assertRaises(RuntimeError):
            migrate(
                'language = "rust-cuda"\ncargo-manifest = "Cargo.toml"\ndepends = ["torch"]\n'
            )


if __name__ == "__main__":
    unittest.main()
