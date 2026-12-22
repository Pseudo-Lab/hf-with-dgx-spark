"""Adversarial records for the two-output CLI audit."""

import json
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import check as c


class Tuples(unittest.TestCase):
    def test_report(self):
        d = json.loads(c.REPORT.read_text())
        self.assertEqual(c.audit(d), c.verdicts(False))
        for path, bad in [
            (("cpu", "stock", "good"), "pass"),
            (("cpu", "plain", "sign"), "fail"),
            (("cpu", "exact", "sign"), "pass"),
            (("gpu", "stock", "hidden", "status"), "reject"),
            (("gpu", "stock", "good", "exit"), 0),
            (("gpu", "plain", "alias", "file"), True),
            (("gpu", "plain", "missing", "status"), "unsupported"),
            (("gpu", "plain", "wrong", "stdout_rows"), 1),
            (("gpu", "plain", "good", "row", "params", "state_sha256"), "0" * 64),
            (("gpu", "exact", "long", "row", "params", "tokens"), 1025),
            (("gpu", "exact", "long", "row", "verified"), 1),
            (("gpu", "plain", "bit", "row", "timing_mode"), "eager"),
            (("gpu", "exact", "bit", "exit"), True),
            (("gpu", "exact", "bit", "row"), {}),
            (("gpu", "exact", "good", "row", "timers", "wall"), [0.0, 1.0, 1.0]),
            (("gpu", "exact", "good", "row", "timers", "device"), [True, 1.0, 2.0]),
            (("gpu", "exact", "good", "row", "median_ms", "ref_wall"), 0.0),
            (("tests", "bits", 3), 1),
        ]:
            obj = deepcopy(d)
            child = obj
            for name in path[:-1]:
                child = child[name]
            child[path[-1]] = bad
            with self.subTest(path=path):
                self.assertRaises(ValueError, c.outcomes, obj)
        del d["gpu"]["plain"]["bit"]
        self.assertRaises(ValueError, c.outcomes, d)

    def test_mismatch_is_distinct_from_unavailable_or_runtime_error(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "rc").write_text("1\n")
            (folder / "stdout.jsonl").touch()
            log = folder / "cli.log"
            log.write_text("Verification failed for scan")
            self.assertEqual(c.capture_case(folder)["status"], "reject")
            log.write_text("allclose does not accept tuple")
            self.assertEqual(c.capture_case(folder)["status"], "unsupported")
            for text in ("", "No matching workload", "CUDA allocation failed", "tuple"):
                log.write_text(text)
                self.assertRaises(ValueError, c.capture_case, folder)


if __name__ == "__main__":
    unittest.main()
