"""An edit can reuse only tokens present in this request's prompt."""

import importlib.util
import random
import unittest
from pathlib import Path

_PATH = Path(__file__).resolve().parent / "torch-ext/gb10_qwen4_lowbit/prompt_lookup.py"
_spec = importlib.util.spec_from_file_location("lookup", _PATH)
lookup = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lookup)


class EditChecks(unittest.TestCase):
    def instance(self, src, blocks=(8, 16, 32, 64, 128, 256, 512, 1024)):
        return lookup.CodePromptLookup(src, blocks)

    def test_width_growth_and_budget(self):
        src = list(range(1800))
        obj = self.instance(src)
        self.assertIsNone(obj.find(src[:3], 500))
        for length, width in (
            (4, 15),
            (11, 15),
            (12, 31),
            (27, 31),
            (28, 63),
            (55, 63),
            (56, 127),
            (159, 127),
            (160, 255),
            (383, 255),
            (384, 511),
            (1300, 255),
        ):
            with self.subTest(length=length):
                self.assertEqual(
                    obj.find(src[:length], 1023),
                    (length, tuple(src[length : length + width])),
                )
        for cap in (6, 7, 8, 14, 15, 63, 100, 126, 127, 254, 256, 511, 1024):
            result = obj.find(src[:412], cap)
            width = max(
                [0] + [k - 1 for k in (8, 16, 32, 64, 128, 256, 512) if k <= cap + 1]
            )
            self.assertEqual(
                result, (412, tuple(src[412 : 412 + width])) if width else None
            )

    def test_captured_rows_only(self):
        src = list(range(1800))
        for mode in (128, 256, 512, 1024):
            blocks = {
                v: None for v in (8, 16, 32, 64, 128, 256, 512, 1024) if v <= mode
            }
            obj = self.instance(src, blocks)
            self.assertEqual(len(obj.find(src[:430], 991)[1]), min(mode, 512) - 1)
        with self.assertRaises(ValueError):
            self.instance(src, (8, 16, 32, 64))

    def test_control_ids_and_tied_prefix(self):
        source = list(range(2048))
        for token in (248044, 248045, 248046, 248319):
            prompt = source[:408] + [token] + source[408:]
            obj = self.instance(prompt)
            self.assertEqual(obj.find(source[:400], 900), (400, tuple(range(400, 407))))
            self.assertIsNone(obj.find(source[:403], 150))
            self.assertIsNone(obj.find(prompt[:412], 100))
        repeated = source[:70] + [3000] + source[:60] + [4000] * 350
        obj = self.instance(repeated)
        self.assertIsNone(obj.find(source[:58], 128))
        self.assertEqual(obj.find(source[:50], 128), (121, tuple(source[50:57])))

    def test_never_uses_future_output(self):
        rng = random.Random(212)
        for _ in range(25):
            src = [rng.randrange(1500) for _ in range(1200)]
            group = self.instance(src)
            other = self.instance([5000] * 800)
            for n in range(7, 1150, 31):
                prefix = src[:n]
                before = prefix.copy()
                room = rng.randrange(7, 620)
                start, offer = group.find(prefix, room)
                self.assertEqual(start, n)
                self.assertEqual(tuple(src[start : start + len(offer)]), offer)
                self.assertLessEqual(len(offer), room)
                self.assertIsNone(other.find(prefix, room))
                self.assertEqual(prefix, before)
                self.assertEqual(group.find(prefix, room), (start, offer))


if __name__ == "__main__":
    unittest.main()
