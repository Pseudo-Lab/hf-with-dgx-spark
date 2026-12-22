"""Perturb a small completion record, including EOS and competing wall clocks."""

import copy
import unittest

import localai_check as peer
import raw_http_check as check


def cache(n):
    entries = {
        "conv": (32, 1056770),
        "recurrent": (30, 15728640),
        "length": (30, 30),
        "keys": (10, 5120 * n),
        "values": (10, 5120 * n),
        "groups": (10, 1280 * ((n + 3) // 4)),
        "tail": (10, 10240),
    }
    return {
        k: {"tensors": a, "elements": b, "sha256": "4" * 64}
        for k, (a, b) in entries.items()
    }


def sample(width=4):
    p = {"count": 512, "ids": "1" * 64}
    q = {
        "output": "2" * 64,
        "logits": "3" * 64,
        "tokens": 128,
        "eos": False,
        "cache": cache(639),
    }
    r = {
        "start": 100,
        "elapsed": 1500000000,
        "output": q["output"],
        "input": p["ids"],
        "text": "5" * 64,
        "decoded": "5" * 64,
        "chunks": [123000000, 130000000, 1393000000],
        "finish": "length",
        "usage": {"prompt_tokens": 512, "completion_tokens": 128, "total_tokens": 640},
    }
    return (
        {"wall": 1800000000, "clients": [copy.deepcopy(r) for _ in range(width)]},
        [p] * width,
        [q] * width,
    )


class TestBurst(unittest.TestCase):
    def test_clocks(self):
        r, p, q = sample()
        r["clients"][-1]["start"] += 200000000
        values = check.burst(r, p, q)
        self.assertEqual(values["ttft_ms"], 123.0)
        self.assertEqual(values["decode_tps"], 100.0)
        self.assertAlmostEqual(values["aggregate_tps"], 512 / 1.7)
        self.assertEqual(values["worst_gap_ms"], 1263.0)
        self.assertTrue(values["length"])
        self.assertEqual(values["tokens"], 512)

    def test_reject(self):
        for key, value in (
            ("elapsed", 1392999999),
            ("elapsed", True),
            ("start", -1),
            ("finish", "stop"),
            ("text", "7" * 64),
            ("decoded", "6" * 64),
            ("output", "6" * 64),
            ("input", "0" * 64),
            ("chunks", [1, 10, 9]),
            ("chunks", [1]),
            ("chunks", [3, 3]),
            ("chunks", [False, 33]),
            ("chunks", [2, 4] * 78),
        ):
            r, p, q = sample()
            r["clients"][2][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                check.burst(r, p, q)
        r, p, q = sample()
        q[0]["cache"]["keys"]["elements"] += 1
        with self.assertRaises(ValueError):
            check.burst(r, p, q)
        r, p, q = sample()
        r["clients"][1]["usage"]["completion_tokens"] = 127
        with self.assertRaises(ValueError):
            check.burst(r, p, q)

    def test_compare(self):
        r, p, q = sample(1)
        cel = peer.CELLS[0]
        key = peer.key(cel)
        base = check.burst(r, p, q)
        a = {
            (part, name): dict(base) for part in check.ARMS for name in check.names(cel)
        }
        other = {
            key: {
                arm: {
                    part: [[[125, 50, 246, 300], [base["text"][0]]] for _ in range(4)]
                    for part in check.ARMS
                }
                for arm in peer.ARMS
            }
        }
        for arm in check.ARMS:
            a[arm, check.names(cel)[0]]["ttft_ms"] = 1e7
        result = check.aggregate(cel, a, other)
        self.assertEqual(result["median"]["ttft_ms"], 123)
        self.assertEqual(result["vs_peer"]["master"]["decode_tps"], 2)
        self.assertEqual(result["vs_peer"]["master"]["ttft_ms"], 0.5)
        self.assertEqual(result["text_matches"], {"release": 6, "master": 6})
        q[0].update(eos=True, tokens=127, cache=cache(638))
        r["clients"][0].update(
            finish="stop",
            usage={"prompt_tokens": 512, "completion_tokens": 127, "total_tokens": 639},
        )
        x = check.burst(r, p, q)
        self.assertFalse(x["length"])
        a["b", check.names(cel)[2]] = x
        self.assertIsNone(check.aggregate(cel, a, other)["vs_peer"])

    def test_admissions(self):
        jobs = [tuple(x) for band in check.BANDS for x in check.schedule(band)]
        self.assertEqual(len(jobs), 40)
        self.assertEqual(
            set(jobs), {(part, f) for part in check.ARMS for f in peer.file_hashes()}
        )
        self.assertEqual(len(check.ORDER), 5)
        self.assertNotIn(peer.key(peer.CHECKPOINT), check.ORDER)
        self.assertEqual(check.config(check.DENSE, "one")["capacity"], 32768)
        self.assertEqual(check.config(check.W3, "many")["group"], 4)
        self.assertIsNone(check.config(check.W3, "many")["draft"])


if __name__ == "__main__":
    unittest.main()
