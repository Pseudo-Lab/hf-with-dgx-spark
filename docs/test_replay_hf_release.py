"""No model, compiler or GPU needed for the HF replay boundary checks."""

import hashlib
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import replay_hf_release as runner


class ReplayInputs(unittest.TestCase):
    def test_clean_environment(self):
        with patch.dict(
            os.environ,
            {
                "HF_TOKEN": "test",
                "HUGGING_FACE_HUB_TOKEN": "test",
                "KERNELS_CACHE": "/wrong",
                "PYTHONPATH": "wrong",
            },
        ):
            d = runner.env(Path("/isolated"))
        self.assertFalse(
            d.keys() & {"PYTHONPATH", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"}
        )
        self.assertEqual(d["HF_HUB_OFFLINE"], "1")
        self.assertEqual(d["KERNELS_CACHE"], "/isolated/cache")

    def test_rejects_stale_metadata_or_source_before_timing(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            package = p / "kernels"
            (package / "_internals" / "cli").mkdir(parents=True)
            (package / "__init__.py").write_text('__version__="0.19.1"')
            (package / "_internals" / "__init__.py").touch()
            (package / "_internals" / "cli" / "__init__.py").write_text(
                'def main(): raise RuntimeError("Unexpected CLI call")'
            )
            (p / runner.CLI).write_text("value = 1")

            def probe(version, sha):
                return subprocess.run(
                    [
                        sys.executable,
                        "-IB",
                        "-c",
                        runner.BOOT,
                        tmp,
                        version,
                        sha,
                        "prepare",
                    ],
                    check=False,
                    cwd=p,
                    capture_output=True,
                    text=True,
                    env=runner.env(p),
                )

            right = hashlib.sha256((p / runner.CLI).read_bytes()).hexdigest()
            self.assertEqual(probe("0.19.1", right).returncode, 0)
            for version, sha, title in [
                ("0.20.0.dev0", right, "Expected kernels"),
                ("0.19.1", "a" * 64, "Wrong benchmark implementation"),
            ]:
                r = probe(version, sha)
                self.assertNotEqual(r.returncode, 0)
                self.assertIn(title, r.stderr)
                self.assertNotIn("Unexpected CLI call", r.stderr)

    def test_build_must_match(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(
                runner.hub, "package", return_value=("revision", "0" * 40, {})
            ),self.assertRaisesRegex(ValueError, "Rebuild")
        ):
            runner.stage(Path(tmp), Path(tmp) / "target")


if __name__ == "__main__":
    unittest.main()
