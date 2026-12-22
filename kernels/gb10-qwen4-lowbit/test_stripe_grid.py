"""Tamper checks for BF16 scale bytes and normalized expert weights."""

import hashlib
import struct
import unittest

import stripe_grid as run
import stripe_grid_check as check


class Scales(unittest.TestCase):
    def test_bytes(self):
        for i in range(256):
            x = check.bf16(0x3F00 + i)
            self.assertEqual(check.code(x * x, 1.0), i)
        for i in (0, 1, 126, 127, 128, 129, 253, 254):
            x = (check.bf16(0x3F00 + i) + check.bf16(0x3F01 + i)) / 2
            self.assertEqual(check.code(x * x, 1.0), i + (i % 2))

    def test_limits(self):
        for power in (float("nan"), 0.0, -1.0, 0.01, 4.0, 8.0):
            with self.assertRaises(ValueError):
                check.code(power, 1.0)

    def test_two_passes(self):
        buf = struct.pack("<d", 128 * 2048.0) * 2048
        digest = hashlib.sha256(buf).hexdigest()
        row = {"layer": 0, "input": "1" * 64, "energy": 1024.0}
        m = [0, row["input"], digest, 1024.0]
        scales = bytes([128]) * 2048
        val = run.independent(buf, row, scales, 1.0, 2048, m)
        self.assertEqual(val["histogram"][128], 2048)
        with self.assertRaises(ValueError):
            run.independent(buf, row, scales[:-1] + b"\x81", 1.0, 2048, m)
        with self.assertRaises(ValueError):
            run.independent(buf[:-8], row, scales, 1.0, 2048, m)
        with self.assertRaises(ValueError):
            run.independent(buf, row, scales, 1.0, 512, m)

    def test_budget(self):
        self.assertEqual(check.BYTES, 245760)
        self.assertEqual(
            check.score.BUDGET - check.score.model_bytes([84] * 80) - check.BYTES, 2386
        )

    def test_counts(self):
        ref = {"layer": 0, "side": "gate_up_proj", "input": "f" * 64, "energy": 8.0}
        item = dict(
            ref,
            candidates={"stripe": {"loss": 0.5, "words": "1" * 64}},
            scales="2" * 64,
            stripes="3" * 64,
            histogram=[8] * 256,
        )
        self.assertEqual(check.summary(item, ref, 0), 0.0625)
        for key, value in [
            ("histogram", [8] * 255),
            ("histogram", [True] * 256),
            ("stripes", ""),
            ("energy", 8.1),
            ("input", "0" * 64),
            ("layer", 1),
        ]:
            with self.assertRaises(ValueError):
                check.summary(dict(item, **{key: value}), ref, 0)


if __name__ == "__main__":
    unittest.main()
