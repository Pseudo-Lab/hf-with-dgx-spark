"""Exercise route selection, ordering, fallback and timing audits on the CPU."""

import unittest
from contextvars import ContextVar
from copy import deepcopy
from types import SimpleNamespace

import check_hf_prompt_routes as q


def events(n, arm):
    label = "w3" if arm == "w3" else "exp"
    limit = next(x for x in (128, 512, 1024, 2048) if x >= n)
    return {
        "routed": 40,
        "residual": 80,
        "job_transfer": 1,
        f"prompt_routes_{limit}": 40,
        "w3_prompt_inverse" if arm == "w3" else "exp_staged": 40,
        **{
            f"{label}_fused_{size}_{side}": 40
            for size in ("one", "short", "mid", "long")
            for side in ("up", "down")
            if side == "up" or size != "one"
        },
    }


def synthetic(i):
    answer = {"tokens": 2, "output": "h", "cache": {"x": "1"}}
    d = {
        "index": i,
        "mode": q.pf.config(i)[0],
        "events": {},
        "prompt": {k: {"id": 13} for k in q.PROMPTS},
        "answer": {k: answer for k in q.ANSWERS},
    }
    d["calls"] = [
        {"key": k, "policy": policy, "id": 13, "ns": (10 if policy == "direct" else 20)}
        for k, policy in q.schedule(i)
    ]
    d["complete"] = [
        {
            "key": k,
            "policy": policy,
            "output": "h",
            "cache": q.ev.fingerprint(answer["cache"]),
            "first_ns": 2,
            "last_ns": 9,
            "total_ns": 10,
        }
        for k, policy in q.full(i)
    ]
    return d


class TestRoutes(unittest.TestCase):
    def test_geometry(self):
        for arm in ("w3", "staged"):
            for n in (13, 38, 128, 129, 512, 513, 1024, 1025, 2048):
                hits = events(n, arm)
                q.pf.dispatch(hits, n, arm, direct=True)
                self.assertRaises(ValueError, q.pf.dispatch, hits, n, arm)
                for name in (
                    "job_transfer",
                    "w3_inverse",
                    "prompt_routes_512",
                    "routed",
                ):
                    self.assertRaises(
                        ValueError,
                        q.pf.dispatch,
                        {**hits, name: 2},
                        n,
                        arm,
                        direct=True,
                    )
            for n in (12, 2049):
                self.assertRaises(
                    ValueError, q.pf.dispatch, events(13, arm), n, arm, direct=True
                )

    def test_crossover(self):
        for i in q.INDICES:
            self.assertEqual(q.order(i, q.PROMPTS), q.order(7 - i, q.PROMPTS)[::-1])
            self.assertEqual(len(q.schedule(i)), 240)
            self.assertEqual(
                [x[1] for x in q.schedule(i)][:4],
                q.order(i, q.POLICIES) + q.order(7 - i, q.POLICIES),
            )
            self.assertRaises(ValueError, q.order, 2, q.POLICIES)
            base = synthetic(i)
            q.timings(base, i)
            for group, field, value in (
                ("calls", "id", 10),
                ("calls", "ns", True),
                ("complete", "total_ns", 1),
                ("complete", "cache", "bad"),
                ("calls", "key", "no"),
                ("complete", "policy", "x"),
            ):
                d = deepcopy(base)
                d[group][0][field] = value
                self.assertRaises(ValueError, q.timings, d, i)
            for group in ("calls", "complete"):
                d = deepcopy(base)
                d[group].pop()
                self.assertRaises(ValueError, q.timings, d, i)

    def test_summary(self):
        rows = [synthetic(i) for i in q.INDICES]
        result = q.aggregate(rows)
        self.assertEqual(result["bf16"]["direct"]["active_ns"], 190)
        self.assertEqual(result["w3-shared"]["ranked"]["complete_ns"], 40)
        self.assertRaises(ValueError, q.aggregate, rows[::-1])
        rows[1]["prompt"]["conv"]["id"] = 14
        self.assertRaises(ValueError, q.aggregate, rows)

    def test_restore(self):
        m = SimpleNamespace(
            front=SimpleNamespace(_WATCH=ContextVar("watch", default="on")),
            _ACTIVE=ContextVar("routes", default=True),
            _PENDING=ContextVar("pending", default=None),
        )
        with self.assertRaises(RuntimeError), q.session(m, "ranked"):
            self.assertIsNone(m.front._WATCH.get())
            self.assertFalse(m._ACTIVE.get())
            raise RuntimeError
        self.assertTrue(m._ACTIVE.get())
        self.assertEqual(m.front._WATCH.get(), "on")
        with q.session(m, "direct"):
            self.assertTrue(m._ACTIVE.get())
        m._PENDING.set([])
        with self.assertRaises(ValueError), q.session(m, "direct"):
            pass


if __name__ == "__main__":
    unittest.main()
