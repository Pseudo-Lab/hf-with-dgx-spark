"""Mutation checks for the mixed BF16 reduction and its two captured kernels."""

import unittest
from pathlib import Path

import check_ptx
import panel_exchange_check as c


class Exchange(unittest.TestCase):
    def test_same_operands(self):
        d = {
            "predecessor": c.PREVIOUS,
            "ptx": dict(zip(c.ORDER, (c.BEFORE, c.AFTER), strict=True)),
        }
        d["arms"] = {k: {"ptx": v} for k, v in d["ptx"].items()}
        c.identities(d, False)
        d["arms"]["leader"]["ptx"] = c.AFTER
        with self.assertRaises(ValueError):
            c.identities(d, False)

    def test_masks_and_stores(self):
        source = Path(c.__file__).parent / "torch-ext/gb10_qwen4_lowbit/device.ptx"
        text = source.read_text()
        check_ptx.mixed_panel_ptx(text)
        for k in (2048, 4096):
            key = f".visible .entry panel_i8_mixed_{k}_32("
            header, body = text.split(key, 1)
            for old, new in (
                ("recv,send,4,31", "recv,send,2,31"),
                ("@write st.global.b16", "st.global.b16"),
            ):
                with self.subTest(k=k, change=old), self.assertRaises(ValueError):
                    check_ptx.mixed_panel_ptx(header + key + body.replace(old, new, 1))


if __name__ == "__main__":
    unittest.main()
