"""CPU regression checks for the archived GB10 TVM FFI comparison."""

import json
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path

import audit
import check_build


class Outcomes(unittest.TestCase):
    def setUp(self):
        self.docs = [audit.read(audit.OUT / name) for name in audit.ARCHIVES]
        self.ref = audit.reference(audit.OUT / "lowbit/reference.json")

    def validate(self):
        return audit.check(self.docs, self.ref, archive=True)

    def test_model(self):
        row = self.validate()
        self.assertEqual(row["model"]["both"]["oxide"]["n"], 32)
        self.assertEqual([len(b) for b in row["operator"]], [14, 14])

    def test_different_trace(self):
        self.docs[0]["model"][2]["trace"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "scores"):
            self.validate()

    def test_permuted(self):
        self.docs[1]["model"].reverse()
        rows = self.docs[1]["model"]
        rows[0], rows[1] = rows[1], rows[0]
        with self.assertRaisesRegex(ValueError, "scores"):
            self.validate()

    def test_capture(self):
        for doc in self.docs:
            for run in doc["model"]:
                run["launches"]["capture-32"] = 0
        with self.assertRaisesRegex(ValueError, "dispatch"):
            self.validate()

    def test_warmup(self):
        self.docs[1]["operator"]["timings"][1]["oxide"].pop()
        with self.assertRaisesRegex(ValueError, "samples"):
            self.validate()

    def test_changed_id(self):
        self.docs[0]["model"][0]["samples"][0]["ids"] = "a" * 64
        with self.assertRaisesRegex(ValueError, "IDs"):
            self.validate()

    def test_changed_proposals(self):
        self.docs[1]["decisions"]["code"][0][0] = 0
        with self.assertRaisesRegex(ValueError, "MTP decisions"):
            self.validate()


class Metadata(unittest.TestCase):
    def test_no_extra_files_or_changed_digests(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            lib = "_krew_oxide_gated_cuda_123abcd"
            files = {
                lib + ".so": b"abc",
                "_ops.py": (lib + ".so").encode(),
                "__init__.py": (
                    check_build.HERE / "tvm-ffi-ext" / check_build.NAME / "__init__.py"
                ).read_bytes(),
            }
            import base64

            for k, v in files.items():
                (root / k).write_bytes(v)
            meta = {
                "id": lib,
                "name": "krew-oxide-gated",
                "version": 1,
                "build-layout": "files",
                "license": "Apache-2.0",
                "backend": {"type": "cuda", "archs": ["12.1"]},
                "digest": {
                    "algorithm": "sha256",
                    "files": {
                        k: base64.b64encode(sha256(v).digest()).decode()
                        for k, v in files.items()
                    },
                },
            }
            (root / "metadata.json").write_text(json.dumps(meta))
            self.assertEqual(check_build.metadata(root), root / (lib + ".so"))
            (root / "extra").touch()
            with self.assertRaisesRegex(ValueError, "snapshot files"):
                check_build.metadata(root)
            (root / "extra").unlink()
            (root / (lib + ".so")).write_bytes(b"broken")
            with self.assertRaisesRegex(ValueError, "digest"):
                check_build.metadata(root)


if __name__ == "__main__":
    unittest.main()
