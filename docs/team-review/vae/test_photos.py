"""Small adversarial cases for the reconstruction diagnostic. No GPU needed."""

import unittest

from verify_photos import ROOT, analyze, load, metrics


def histogram(errors):
    bins = [0] * 256
    for n in errors:
        bins[n] += 1
    return bins


class Test(unittest.TestCase):
    def test_8_bit_peak(self):
        ones = {"channels": histogram([255] * 3), "pixels": histogram([255])}
        self.assertEqual(metrics(ones, 1)["psnr_db"], 0)
        h = {"channels": histogram([0, 0, 0]), "pixels": histogram([0])}
        self.assertIsNone(metrics(h, 1)["psnr_db"])

    def test_mixed(self):
        h = {"channels": histogram([1, 0, 5, 0, 0, 1]), "pixels": histogram([5, 1])}
        v = metrics(h, 2)
        self.assertEqual((v["sse"], v["within1"], v["max"]), (27, 1, 5))
        for errors in ([0, 0], [5, 5], [1, 1], [2, 5]):
            with self.subTest(errors=errors), self.assertRaises(ValueError):
                metrics(h | {"pixels": histogram(errors)}, 2)
        h["channels"][10] = True
        with self.assertRaises(ValueError):
            metrics(h, 2)

    def test_receipts(self):
        f = ROOT / "photo-histograms.json"
        d = load(f)
        self.assertEqual(len(analyze(d)), 6)
        for field in ("rgb", "outputs", "image", "baseline", "source"):
            x = load(f)
            row = x["results"][1]
            if field == "rgb":
                row[field]["DD"] = "invalid"
            elif field == "outputs":
                row[field][1]["KK"] = "a" * 64
            elif field == "image":
                row[field]["height"] += 1
            else:
                row[field]["KK"]["channels"][0] += 1
            with self.subTest(field=field), self.assertRaises(ValueError):
                analyze(x)


if __name__ == "__main__":
    unittest.main()
