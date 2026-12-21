"""Offline arithmetic and integrity tests for the published recipe fixture."""

import copy
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_hf_recipe as r

Z = "0" * 64


def cache(n):
    return {
        k: {"tensors": a, "elements": b, "sha256": Z}
        for k, a, b in (
            ("conv", 32, 1056770),
            ("recurrent", 30, 15728640),
            ("length", 30, 30),
            ("keys", 10, 5120 * n),
            ("values", 10, 5120 * n),
            ("groups", 10, 1280 * ((n + 3) // 4)),
            ("tail", 10, 10240),
        )
    }


def sample():
    proofs = {}
    paths = {}
    runs = []
    for k in r.files.KINDS:
        n = r.files.PREFIX[k]
        state = cache(n + r.N - 1)
        proofs[k] = {
            "input": r.files.IDS[k],
            "prefix": n,
            "tokens": r.N,
            "logits": Z,
            "scores": Z,
            "output": Z,
            "text": Z,
            "cache": state,
            "shape": [r.N, r.ev.V],
            "eos": [17, 119, 256],
        }
        path = {
            "history": [[1, 1, 0, 0] for _ in range(r.N - 2)],
            "cycles": [],
            "paired": [],
            "groups": [],
        }
        paths[k] = path
        for i, ns in enumerate((12, 40, 30, 80)):
            runs.append(
                {
                    "kind": k,
                    "run": i,
                    "usage": r.response("", n)["usage"],
                    "output": Z,
                    "text": Z,
                    "cache": r.ev.fingerprint(state),
                    "path": r.ev.fingerprint(path),
                    "gen_ns": 10,
                    "server_ns": 11,
                    "wall_ns": ns,
                }
            )
    ref = {"verified": Z, "recipe": r.source() | {"proofs": proofs}}
    worker = {
        "recipe": copy.deepcopy(ref["recipe"])
        | {"control": Z, "runs": runs, "paths": paths}
    }
    return ref, worker


class Input(unittest.TestCase):
    def test_unmasked(self):
        class Mask(list):
            def tolist(self):
                return list(self)

        mask = Mask(r.ev.EOS)
        stub = SimpleNamespace(eos=mask)
        with self.assertRaises(ArithmeticError), r.nonstopping(stub):
            self.assertEqual(stub.eos, [])
            raise ArithmeticError
        self.assertIs(stub.eos, mask)
        self.assertTrue(r.loop.body("test")["ignore_eos"])

    def test_budget(self):
        b = r.files.budget()
        self.assertEqual(b["shards"], 35378757100)
        self.assertEqual(b["text"], 33912789252)
        self.assertAlmostEqual(b["experts_bpw"], 4.500030517578125)
        self.assertEqual(b["text_scales"], 3337859076)
        self.assertAlmostEqual(b["text_bpw"], 4.886739300905075)
        a = r.files.ring_budget()
        self.assertEqual(a["text"], 24014620160)
        self.assertEqual(a["shards"], 24908023424)
        self.assertAlmostEqual(a["text_bpw"], 3.4604404627454355)
        with self.assertRaises(ValueError):
            r.files.checked(b"x", Z)

    def test_rates(self):
        ref, d = sample()
        self.assertEqual(r.control(ref, "", False)["logits"], 512 * 248320)
        rec = r.validate_runs(d, ref)
        self.assertEqual(rec["code"]["http"], r.N * 1e9 / 40)
        second = copy.deepcopy(rec)
        second["prose"]["http"] = 1.0
        out = r.summarize([rec, second], "prose")
        self.assertEqual(out["mean_http"], (r.N * 1e9 / 40 + 1) / 2)
        self.assertEqual(out["reported_single"], 79)
        with self.assertRaises(ValueError):
            r.summarize([rec], "code")

    def test_controls(self):
        for key, val in [
            ("eos", [240, 5]),
            ("scores", "a" * 64),
            ("prefix", 16),
            ("cache", cache(285)),
        ]:
            ref, _ = sample()
            ref["recipe"]["proofs"]["code"][key] = val
            with self.assertRaises(ValueError):
                r.control(ref, "", False)
        ref, _ = sample()
        ref["recipe"]["mask_eos"] = True
        with self.assertRaises(ValueError):
            r.control(ref, "", False)

    def test_runs(self):
        for key, val in [
            ("gen_ns", 300),
            ("wall_ns", True),
            ("text", "a" * 64),
            ("kind", "prose"),
            ("run", 2),
            ("usage", {}),
            ("cache", Z),
            ("path", Z),
        ]:
            ref, d = sample()
            d["recipe"]["runs"][0][key] = val
            with self.assertRaises(ValueError):
                r.validate_runs(d, ref)
        ref, d = sample()
        d["recipe"]["runs"].pop()
        with self.assertRaises(ValueError):
            r.validate_runs(d, ref)

    @unittest.skipUnless(
        os.environ.get("GB10_CHECK_LOOPBACK") == "1", "local socket opt-in"
    )
    def test_socket(self):
        with r.loop.Local() as server:
            reply, inner, total = server.roundtrip("서울", lambda s: r.response(s, 1))
            self.assertEqual(reply, r.response("서울", 1))
            self.assertGreaterEqual(total, inner)
            with self.assertRaises(ArithmeticError):
                server.roundtrip("x", lambda _: 1 / 0)


if __name__ == "__main__":
    unittest.main()
