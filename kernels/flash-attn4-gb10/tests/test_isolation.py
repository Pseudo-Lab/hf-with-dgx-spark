"""Check the default and opt-in plans without launching any GPU kernels."""

import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run
import sweep


class IsolationTests(unittest.TestCase):
    def test_unsafe_cases_get_separate_processes_and_outputs(self):
        default = list(run.jobs(Path("out")))
        opt_in = list(run.jobs(Path("out"), allow_unsafe_asymmetric=True))
        flag = "--allow-unsafe-asymmetric"
        self.assertEqual([cmd for cmd in opt_in if flag not in cmd], default)
        self.assertEqual(len(default), 80)
        self.assertEqual(len({cmd[cmd.index("--output") + 1] for cmd in opt_in}), len(opt_in))
        manifest = json.loads((run.ROOT / "inputs/sweep.json").read_text())
        unsafe = {c["id"] for c in manifest["cases"] if c["shape"][6] > c["shape"][5]}
        self.assertEqual(len(unsafe), 12)
        isolated = [cmd for cmd in opt_in if flag in cmd]
        self.assertEqual(len(isolated), len(unsafe) * len(manifest["seeds"]) * len(sweep.MODES))
        self.assertEqual({cmd[cmd.index("--case-id") + 1] for cmd in isolated}, unsafe)

    def test_default_skip_and_checkpoint_identity(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(sweep.torch.cuda, "init"), \
             patch.object(sweep.torch.cuda, "get_device_capability", return_value=(12, 1)), \
             patch.object(sweep.torch.cuda, "get_device_name", return_value="mock"), \
             patch.object(sweep, "setup_methods", return_value=({}, {}, {})), \
             patch.object(sweep, "measure", side_effect=lambda case, *args: {**case, "results": {}}), \
             contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            cmd = next(run.jobs(Path(tmp)))[1:]
            result = Path(cmd[cmd.index("--output") + 1])
            manifest = json.loads(Path(cmd[cmd.index("--manifest") + 1]).read_text())
            safe = next(c for c in manifest["cases"] if c["shape"][6] == c["shape"][5])
            unsafe = next(c for c in manifest["cases"] if c["shape"][6] > c["shape"][5])
            manifest["cases"] = [safe, unsafe]
            path = Path(tmp) / "fixture.json"
            path.write_text(json.dumps(manifest))
            cmd[cmd.index("--manifest") + 1] = str(path)
            with patch.object(sys, "argv", cmd):
                sweep.main()
            doc = json.loads(result.read_text())
            self.assertEqual([c["id"] for c in doc["skipped_cases"]], [unsafe["id"]])
            self.assertTrue(all(c["reason"] for c in doc["skipped_cases"]))
            self.assertEqual([c["id"] for c in doc["cases"]], [safe["id"]])
            self.assertFalse(doc["allow_unsafe_asymmetric"])
            with patch.object(sys, "argv", cmd + ["--correctness-only"]), self.assertRaisesRegex(RuntimeError, "identity"):
                sweep.main()
            with patch.object(sys, "argv", cmd + ["--allow-unsafe-asymmetric"]), self.assertRaises(SystemExit):
                sweep.main()
            isolated = cmd + ["--case-id", unsafe["id"], "--allow-unsafe-asymmetric"]
            isolated_path = Path(tmp) / "isolated.json"
            isolated[isolated.index("--output") + 1] = str(isolated_path)
            with patch.object(sys, "argv", isolated):
                sweep.main()
            doc = json.loads(isolated_path.read_text())
            self.assertTrue(doc["allow_unsafe_asymmetric"])
            self.assertEqual([c["id"] for c in doc["cases"]], [unsafe["id"]])
