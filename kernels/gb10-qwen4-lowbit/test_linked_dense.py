"""Boundary, cross-run trace and ABBA checks for lossless generation."""

import unittest
from copy import deepcopy

import linked_dense_check as c


def example():
    # Keep a prefix that needs both captures even for the shortest prompt.
    history = [[127, 127, 127, 126] for _ in range(49)]
    cycles = list(range(len(history)))
    hits = {
        "widths": {"128": [49, 6272]},
        "periodic": 49,
        "history": c.ev.fingerprint([history, cycles]),
    }
    d = {"checks": {}, "runs": [], "proof": {}, "route": {}}
    old = {}
    for k in c.CASES:
        proof = {"tokens": 6273, "output": "1" * 64, "cache": {"k": "3" * 64}}
        d["proof"][k] = proof
        old[k] = hits | {"proof": c.ev.fingerprint(proof)}
        d["route"][k] = {
            "history": deepcopy(history),
            "cycles": cycles[:],
            "paired": list(range(47)),
        }
    for index, mode in enumerate(c.policy()["order"]):
        d["checks"][mode] = {"capture": c.calls(mode), "events": deepcopy(old)}
        for k in c.CASES if index < len(c.MODES) else c.CASES[::-1]:
            d["runs"].append(
                hits
                | {
                    "mode": mode,
                    "case": k,
                    "output": d["proof"][k]["output"],
                    "cache": c.ev.fingerprint(d["proof"][k]["cache"]),
                    "first_ns": 100,
                    "last_ns": 200,
                    "total_ns": 300,
                    "paired": list(range(47)) if mode == "paired" else [],
                }
            )
    return d, {"checked": {c.CONTROL: old}}


class TestLinkedDense(unittest.TestCase):
    def test_equal(self):
        d, old = example()
        report = c.score(d, old)
        self.assertEqual(
            report["usage"]["struct"],
            {"paired": 47, "original": 2, "pairs_calls": 3760},
        )
        self.assertEqual(
            report["timing"]["control"]["prose"]["first_ms"]["all"], [0.0001, 0.0001]
        )

    def test_width_boundary(self):
        route = {"history": [[127, 127, 127, 126]], "cycles": [0]}
        events = {
            "history": c.ev.fingerprint([route["history"], [0]]),
            "widths": {"128": [1, 128]},
            "periodic": 1,
        }
        self.assertEqual(c.dispatch(route, events, 129, 6016)[0], [0])
        self.assertEqual(c.dispatch(route, events, 129, 6017)[0], [])

    def test_mutations(self):
        for change in (
            lambda x: x["checks"]["paired"]["events"]["struct"].update(proof="2" * 64),
            lambda x: x["checks"]["carry32"]["capture"]["64"].update(carry16=89),
            lambda x: x["checks"]["bf16"]["capture"]["128"].pop("bf16_out128"),
            lambda x: x["checks"]["paired"]["capture"]["128"].update(paired_qsa=81),
            lambda x: x["route"]["struct"]["history"][0].__setitem__(2, 126),
            lambda x: x["route"]["conv"]["paired"].append(47),
            lambda x: x["route"]["prose"]["paired"].__setitem__(0, False),
            lambda x: x["runs"][0].update(mode="other"),
            lambda x: x["runs"][0].update(case="bad"),
            lambda x: x["runs"][2].update(first_ns=0),
            lambda x: x["runs"][3].update(cache="a" * 64),
            lambda x: x["runs"][-3].update(history="b" * 64),
            lambda x: x["runs"][0].update(paired=[0]),
            lambda x: x["runs"][1].update(output="0" * 64),
            lambda x: x["runs"][1].update(periodic=48),
        ):
            d, old = example()
            change(d)
            with self.assertRaises(ValueError):
                c.score(d, old)


if __name__ == "__main__":
    unittest.main()
