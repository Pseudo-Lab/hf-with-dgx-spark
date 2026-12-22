"""Reject changed references, repeated clocks, dispatch drift and mixed public IDs."""

import sys
import unittest
from copy import deepcopy
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_hf_public as p


def fixture():
    control = p.stock(p.OUT.parent)["public"]
    proof = []
    seen = {"verified": "0" * 64, "proof": proof}
    paths = []
    rows = []
    for i, v in enumerate(control["samples"]):
        n = v["output_tokens"]
        stamp = {"digest": i}
        gold = {
            "tokens": n,
            "tag": v["tag"],
            "cache": stamp,
            "eos": v["stop"] == "stop",
            "input": v["ids_sha256"],
            "logits": "d" * 64,
            "output": v["output_sha256"],
        }
        proof.append(gold)
        path = {
            "verification_blocks": n // 2,
            "verified_proposals": n // 2,
            "matches": n - 1 - n // 2,
            "periodic_blocks": 0,
            "paired_steps": 0,
            "largest": 2,
            "cycles1024": 0,
            "sha256": "e" * 64,
        }
        paths.append(path)
        rows.append(
            {
                "tag": v["tag"],
                "tokens": n,
                "output": gold["output"],
                "cache": p.ev.fingerprint(stamp),
                "route": p.ev.fingerprint(path),
                "first_ns": 12000000,
                "last_ns": 5000000000,
                "total_ns": 5020000000,
            }
        )
    panel = {
        "proof": p.ev.fingerprint(proof),
        "control": seen["verified"],
        "verified": [p.ev.fingerprint(t) for t in proof],
        "paths": paths,
        "trials": [
            {"order": "forward", "samples": rows},
            {"order": "reverse", "samples": deepcopy(rows[::-1])},
        ],
    }
    return panel, seen, control


class Public(unittest.TestCase):
    def test_driver_fields(self):
        control = p.stock(p.OUT.parent)
        env = {"driver": control["driver"], "gpu": control["gpu"]}
        proof = p.reference_record(env, "bf16", control["verified"], None, {}, "b" * 64)
        self.assertEqual(proof["driver"], control["driver"])
        self.assertEqual(proof["public_driver_sha256"], "b" * 64)
        with self.assertRaises(ValueError):
            p.reference_record(env, "bf16", control["verified"], None, {}, "not-sha")

    def test_pairing(self):
        data, expected, base = fixture()
        variants = p.runs(data, expected, base, "base")
        self.assertEqual(variants[0], variants[1])
        rows, summary = p.panel.scores(base, variants)
        self.assertEqual(summary["matching_ids"], 48)
        peer = p.paired(rows, rows)
        self.assertEqual(peer["decode"]["other_eight"][2], 1.0)
        self.assertEqual(peer["total"]["omit_one_min"], 1.0)
        self.assertEqual(peer["decode"]["primary_faster_prompts"], 0)

    def test_peers(self):
        peers = p.external()
        self.assertEqual(len(peers), 16)
        self.assertEqual(peers[p.panel.ISOLATED][1]["matching_ids"], 24)
        self.assertEqual(peers["Hibana fast W3"][1]["matching_ids"], 0)

    def test_reject(self):
        panel, proof, base = fixture()
        for path, value in [
            (("proof",), "3" * 64),
            (("control",), "e" * 64),
            (("verified", 5), "f" * 64),
            (("paths", 2, "matches"), 1),
            (("paths", 3, "largest"), 1024),
            (("trials", 0, "order"), "reverse"),
            (("trials", 1, "samples"), panel["trials"][0]["samples"]),
            (("trials", 0, "samples", 1, "first_ns"), True),
            (("trials", 1, "samples", 0, "last_ns"), 500),
            (("trials", 0, "samples", 1, "output"), "d" * 64),
            (("trials", 1, "samples", 3, "cache"), "a" * 64),
            (("trials", 1, "samples", 2, "route"), "d" * 64),
        ]:
            with self.subTest(path=path):
                data = deepcopy(panel)
                target = data
                for key in path[:-1]:
                    target = target[key]
                target[path[-1]] = value
                self.assertRaises(ValueError, p.runs, data, proof, base, "base")
        for key in ("cache", "output", "logits", "input"):
            expected = deepcopy(proof)
            expected["proof"][7][key] = None
            self.assertRaises(ValueError, p.runs, panel, expected, base, "base")


if __name__ == "__main__":
    unittest.main()
