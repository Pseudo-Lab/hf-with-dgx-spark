"""Exercise local snapshot checks without a GPU or downloaded weights."""

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import check_checkpoint as audit


class Snapshot(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "stub.safetensors"
        self.data = {
            "__metadata__": {"format": "pt"},
            "a": {"shape": [3, 2], "dtype": "BF16", "data_offsets": [0, 12]},
            "b": {"shape": [1], "dtype": "I64", "data_offsets": [12, 20]},
        }

    def check(self, payload=bytes(20)):
        raw = json.dumps(self.data).encode()
        self.path.write_bytes(len(raw).to_bytes(8, "little") + raw + payload)
        return audit.shard(self.path, {"a", "b"}, hashlib.sha256())

    def test_header(self):
        self.assertEqual(self.check(), (20, {"BF16": 1, "I64": 1}))
        for n in (19, 21):
            with self.assertRaisesRegex(ValueError, "weight data"):
                self.check(bytes(n))

    def test_payload_hash_distinguishes_identical_headers(self):
        a = self.check()
        reference = self.path.stat().st_size, audit.inventory.probe.sha(self.path)
        audit.inventory.verify(self.path, reference)
        self.assertEqual(self.check(bytes(19) + b"x"), a)
        with self.assertRaisesRegex(ValueError, "Content mismatch"):
            audit.inventory.verify(self.path, reference)

    def test_ranges(self):
        for offsets in ([11, 19], [13, 21], [12, 19]):
            self.data["b"]["data_offsets"] = offsets
            with self.assertRaisesRegex(ValueError, "overlap"):
                self.check()
        del self.data["b"]
        with self.assertRaisesRegex(ValueError, "index"):
            self.check()

    def test_reject_invalid_length(self):
        self.path.write_bytes((2**32).to_bytes(8, "little"))
        with self.assertRaisesRegex(ValueError, "length"):
            audit.shard(self.path, set(), hashlib.sha256())

    def test_manifest_and_missing_file_report(self):
        files = audit.manifest()
        self.assertEqual(len(files), 41)
        with self.assertRaisesRegex(ValueError, "model-00033"):
            audit.verify(self.root)
        changed = audit.ev.read(audit.inventory.MANIFEST)
        changed["original"]["files"][audit.SHARDS[4]][1] = "0" * 64
        with (
            patch.object(audit.ev, "read", return_value=changed),
            self.assertRaisesRegex(ValueError, "inventory"),
        ):
            audit.manifest()


if __name__ == "__main__":
    unittest.main()
