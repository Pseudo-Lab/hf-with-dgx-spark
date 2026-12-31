"""Controls for adaptive V8 dispatch and full-model first-token timing."""

import copy
import unittest

import check_hf_adaptive_tiles as q


def fake(i, turn, token, n):
    return [
        {
            "policy": k,
            "id": token,
            "ns": 24 // (1 + q.PAIR.index(k)),
            "calls": {q.dispatch(n)[q.PAIR.index(k)]: 10},
        }
        for k in q.sequence(i, turn)
    ]


class HeldOutTest(unittest.TestCase):
    def test_control(self):
        self.assertEqual(len(q.EXTENT), len(set(q.PINS.values())))
        self.assertEqual(q.dispatch(20479), q.NAMES[:1] * 2)
        self.assertEqual(q.dispatch(20480), q.NAMES)
        self.assertEqual(q.dispatch(30719), q.NAMES)
        self.assertEqual(q.dispatch(30720), q.NAMES[1:] * 2)
        for turn, n in enumerate(q.EXTENT.values()):
            self.assertEqual(
                q.sequence(0, turn), q.sequence(3, turn)[2:] + q.sequence(3, turn)[:2]
            )
            for i in q.v.WORKERS:
                cases = q.order(i + turn)
                self.assertEqual(cases.count(list(q.NAMES)), 3)
                self.assertEqual(cases.count(list(q.NAMES)[::-1]), 3)
                rows = fake(i, turn, 4, n)
                self.assertEqual(q.timings(rows, i, turn, 4, n)["ratio"], 2.0)

    def test_qualified_symbols(self):
        for order, names in ((q.order, q.NAMES), (q.v.order, q.v.NAMES)):
            self.assertCountEqual(q.v.entry_points(order(0)), ("attend", *names))
            invalid = order(0)
            invalid[-1].pop()
            with self.assertRaises(ValueError):
                q.v.entry_points(invalid)

    def test_changed(self):
        for mutate in (
            lambda x: x.pop(),
            lambda x: x[0].update(policy="auto"),
            lambda x: x[1].update(ns=True),
            lambda x: x[2].update(ns=-1),
            lambda x: x[2].update(id=77),
            lambda x: x[2].update(calls={"attend_bands8": 10}),
            lambda x: x[3].update(calls={}),
        ):
            bad = copy.deepcopy(fake(0, 0, 4, 20480))
            mutate(bad)
            with self.assertRaises(ValueError):
                q.timings(bad, 0, 0, 4, 20480)


if __name__ == "__main__":
    unittest.main()
