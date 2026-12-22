"""Guard the retry partition, failure classification, and paired raw evidence."""

import copy
import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import flash_plan as p
import heldout as h
import pack_check as check
import pack_repeat as run

HERE = Path(__file__).resolve().parent


class Dispatch(unittest.TestCase):
    def test_specific_ir(self):
        failure = "IR verification failed: error: unknown: 'cute.copy' op expects pred to have compatible\n shape with: ((8),(1)) but got actual predShape: (1,(1))"
        self.assertTrue(run.rejected(RuntimeError(failure)))
        exc = RuntimeError("ICE IR Verification Failed")
        exc.cause = ValueError(failure.partition(":")[2])
        self.assertTrue(run.rejected(exc))
        for detail in (
            "illegal memory access",
            "device-side assert",
            "unspecified launch failure",
            "out of memory",
        ):
            self.assertFalse(run.rejected(RuntimeError(failure + detail)))
        for invalid in (
            "other",
            failure.replace("cute.copy", "cute.load"),
            failure.replace("(8)", "(4)"),
            failure.partition(":")[2],
        ):
            self.assertFalse(run.rejected(RuntimeError(invalid)))

    def test_unpacked(self):
        stub = SimpleNamespace(
            flash_attn_func=Mock(return_value=("public", 1)),
            _flash_attn_fwd=Mock(return_value=("fixed", 1)),
        )
        original = {"dao_full": object()}
        raw, timed = run.unpacked(stub, original, original)
        for seq in (raw, timed):
            self.assertIs(seq["dao_full"], original["dao_full"])
            self.assertEqual(set(seq), set(p.METHODS))
        self.assertEqual(set(original), {"dao_full"})
        for name in p.METHODS:
            if name == "dao_full":
                continue
            public = name == "hf_stock"
            target = stub.flash_attn_func if public else stub._flash_attn_fwd
            marker = "public" if public else "fixed"
            for causal in (False, True):
                self.assertEqual(raw[name](1, 2, 3, causal, True), (marker, 1))
                self.assertEqual(timed[name](1, 2, 3, causal), marker)
                for lse, call in zip(
                    [True, False], target.call_args_list[-2:], strict=True
                ):
                    option = {"causal": causal, "return_lse": lse, "pack_gqa": False}
                    if not public:
                        option.update(
                            softcap=0.0, tile_mn=tuple(map(int, name[5:].split("x")))
                        )
                    self.assertEqual(call.args, (1, 2, 3))
                    self.assertEqual(call.kwargs, option)

    def test_capacity(self):
        for d in range(8, 193, 8):
            for option in h.methods({"shape": [d], "mask": "dense"}).values():
                a, b = option["mn"]
                self.assertEqual(
                    option["bytes"], 2 * ((d + 15) // 16 * 16) * (a + 2 * b)
                )
        self.assertGreater(
            h.methods({"shape": [256], "mask": "dense"})["hf_stock"]["bytes"], p.BUDGET
        )


class Records(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.docs = check.load(HERE)

    def test_full(self):
        partial = check.cases(self.docs)
        saved = (p.FILES, p.SEEDS, p.IDS, p.methods, p.select, p.verify_cases)
        summary = check.summary(self.docs)
        self.assertEqual(
            p.digest(summary),
            p.digest(json.loads((HERE / "pack-summary.json").read_bytes())),
        )
        self.assertEqual(
            (p.FILES, p.SEEDS, p.IDS, p.methods, p.select, p.verify_cases), saved
        )
        for arm in run.ARMS:
            sub = run.partition(partial, arm)
            self.assertEqual(len(sub), 36 if arm == "stock" else 8)
        for arm in ("stock", "unpacked", "ported"):
            with h.scope(partial):
                for row in self.docs[arm]["rows"]:
                    self.assertEqual(
                        [[r["seed"], r["order"]] for r in row["timing"]["rows"]],
                        p.schedule(row["case"]),
                    )

    def test_tampering(self):
        def row(doc):
            return doc["rows"][0]

        def proof(doc):
            return row(doc)["proof"][0]

        actions = [
            ("probe", lambda d: proof(d)["methods"].update(hf_stock="compiled")),
            ("probe", lambda d: row(d).update(timing={})),
            ("probe", lambda d: proof(d).update(qkv=["2" * 64] * 3)),
            ("ported", lambda d: d["retry"].update(hf_loaded=run.ORIGINAL)),
            ("unpacked", lambda d: d["retry"].update(pack_gqa=None)),
            ("unpacked", lambda d: proof(d).update(seed=0)),
            ("ported", lambda d: proof(d)["fp64"].__setitem__(1, "a" * 64)),
            ("ported", lambda d: proof(d)["methods"].pop("tile_64x64")),
            (
                "ported",
                lambda d: proof(d)["methods"]["hf_stock"].update(changed_native=1),
            ),
            ("stock", lambda d: d["rows"].reverse()),
            ("stock", lambda d: row(d)["timing"]["rows"][0]["order"].reverse()),
            (
                "stock",
                lambda d: row(d)["timing"]["rows"][0]["after"].update(
                    hf_stock="0" * 64
                ),
            ),
            (
                "stock",
                lambda d: proof(d)["methods"]["hf_stock"].update(
                    max_lse_difference=0.03
                ),
            ),
        ]
        for i, (arm, mutate) in enumerate(actions):
            with self.subTest(i=i, arm=arm):
                victim = copy.deepcopy(self.docs[arm])
                mutate(victim)
                del victim["verified"]
                victim["verified"] = p.digest(victim)
                with self.assertRaises(ValueError):
                    check.summary({**self.docs, arm: victim})


if __name__ == "__main__":
    unittest.main()
