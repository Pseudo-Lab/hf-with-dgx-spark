"""Offline tests for the DeltaNet, projection and grouped QSA comparisons."""

import unittest
from copy import deepcopy

import check_hf_panels as b


def worker(i):
    pf = b.pf
    keys = pf.order(i)
    d = {
        "index": i,
        "mode": pf.config(i)[0],
        "events": {},
        "answer": {},
        "prompt": {},
        "decay": [],
    }
    for k in keys:
        d["prompt"][k] = {"id": 123}
        if k in pf.ANSWERS:
            d["answer"][k] = {"tokens": 4, "output": "example", "cache": [7]}
    for name in b.policies(i):
        ns = {"external": 12, "inline": 7, "panels": 5}[name]
        calls = [{"key": k, "ns": ns, "id": 123} for k in keys + keys[::-1]]
        complete = [
            {
                "key": k,
                "first_ns": ns,
                "last_ns": ns + 1,
                "total_ns": ns + 3,
                "output": "example",
                "cache": b.ev.fingerprint([7]),
            }
            for k in keys
            if k in pf.ANSWERS
        ]
        entry = {"policy": name, "proof": b.proof(d), "launches": b.launches(i, name)}
        (d if name == "external" else entry).update(calls=calls, complete=complete)
        d["decay"].append(entry)
    return d


class TestPanels(unittest.TestCase):
    def test_tiles_and_scan_order(self):
        self.assertRaises(ValueError, b.phases, False, False, True, True)
        self.assertRaises(ValueError, b.options, False, True, False, True)
        self.assertEqual(
            b.options(False, tiles=True),
            (
                *b.options(False, True),
                "--qsa-prompt-tiles",
                "auto",
                "--delta-head-order",
            ),
        )
        rows = []
        for i in b.INDICES:
            d = worker(i)
            # Clone the same full trace for all four policies.
            entries = {v["policy"]: v for v in d.pop("decay")}
            d["tiles"] = []
            d["probes"] = [
                {"tokens": n, "ns": 11}
                for n in dict.fromkeys(
                    b.pf.LENGTHS[k] for k in b.pf.order(i) if b.pf.LENGTHS[k] > 6144
                )
            ] * 4
            order = b.policies(i, tiles=True)
            self.assertEqual(order, b.policies(7 - i, tiles=True)[::-1])
            n = 1110 if i in (0, 7) else 1080
            for label in order:
                row = deepcopy(entries["external" if label == "base" else "panels"])
                stats = b.launches(i, label)
                row.update(policy=label, launches=stats)
                d["tiles"].append(row)
                heads = label in ("head_order", "both")
                self.assertEqual(
                    stats["delta_scan_heads" if heads else "delta_scan"], n
                )
                self.assertEqual(stats["fused_delta_panels"], n)
                self.assertEqual(stats["heads_probes"], 4)
                if label in ("tiles", "both"):
                    self.assertEqual(stats["attend_pairs"], 50)
                    self.assertEqual(stats["attend_bands"], n // 3 - 150)
                    self.assertNotIn("attend_grouped", stats)
                else:
                    self.assertEqual(stats["attend_grouped"], n // 3 - 100)
            rows.append(d)
        for group in b.aggregate(rows, tiles=True).values():
            self.assertEqual(group["cases"]["cut"]["both"]["median_ms"], 5e-6)
            self.assertEqual(group["suite"]["base"]["answer_tokens"], 24)
        for path, bad in [
            (("tiles", 0, "policy"), "both"),
            (("tiles", 1, "launches", "attend_pairs"), 40),
            (("tiles", 1, "launches", "attend_bands"), 230),
            (("tiles", 2, "launches", "delta_scan_heads"), 1080),
            (("tiles", 2, "launches", "delta_scan"), 0),
            (("tiles", 3, "launches", "heads_probes"), 1),
            (("tiles", 3, "proof"), "no"),
            (("tiles", 1, "complete", 0, "cache"), "no"),
            (("probes",), rows[0]["probes"][:-1]),
        ]:
            d = deepcopy(rows[0])
            item = d
            for k in path[:-1]:
                item = item[k]
            item[path[-1]] = bad
            with self.subTest(path=path):
                self.assertRaises(ValueError, b.variants, d, tiles=True)

    def test_balance(self):
        for i in b.INDICES:
            self.assertEqual(b.policies(i), b.policies(7 - i)[::-1])
            n = 1110 if i in (0, 7) else 1080
            self.assertEqual(b.launches(i, "panels"), {"fused_delta_panels": n})
        self.assertRaises(ValueError, b.policies, 2)

    def test_controls(self):
        bundle = worker(3)
        b.variants(bundle)
        for path, bad in [
            (("decay", 1, "proof"), "x"),
            (("decay", 2, "launches"), {"fused_delta_inline": 1080}),
            (("decay", 2, "launches"), {"fused_delta_panels": 1079}),
            (("decay", 1, "calls", 0, "ns"), True),
            (("decay", 1, "calls", 2, "id"), 333),
            (("decay", 2, "complete", 1, "cache"), "x"),
            (("calls", 2, "key"), "missing"),
            (("events",), {"prompt": 1}),
            (("decay", 2, "policy"), "external"),
            (("decay", 0, "calls"), []),
        ]:
            d = deepcopy(bundle)
            row = d
            for key in path[:-1]:
                row = row[key]
            row[path[-1]] = bad
            with self.subTest(path=path):
                self.assertRaises(ValueError, b.variants, d)

    def test_projection_arms(self):
        self.assertEqual(b.options(True), ("--prompt-heads",))
        phases = []
        for i in b.INDICES:
            d = worker(i)
            previous = {e["policy"]: e for e in d.pop("decay")}
            joint = previous["panels"]
            phases.append(d)
            d["heads"] = []
            order = b.policies(i, True)
            self.assertEqual(order, b.policies(7 - i, True)[::-1])
            for label in order:
                entry = previous["external"] if label == "separate" else joint
                entry.update(policy=label, launches=b.launches(i, label))
                d["heads"].append(entry)
            calls = joint["launches"]
            w3 = i in (0, 7)
            self.assertEqual(
                calls,
                {
                    "prompt_mix32": (27 if w3 else 26) * 81,
                    "prompt_mix64": 10 * 81,
                    "prompt_heads": (22 if w3 else 21) * 80,
                    "heads_probes": 4,
                },
            )
            d["probes"] = [
                {"tokens": n, "ns": 6112}
                for n in dict.fromkeys(
                    b.pf.LENGTHS[k] for k in b.pf.order(i) if b.pf.LENGTHS[k] > 6144
                )
            ]
            b.variants(d, True)
        for group in b.aggregate(phases, True).values():
            self.assertEqual(group["cases"]["cut"]["joint"]["median_ms"], 5e-6)
            self.assertEqual(group["suite"]["separate"]["answer_tokens"], 24)
        for path, bad in [
            (("heads", 1, "proof"), "x"),
            (("heads", 0, "policy"), "joint"),
            (("heads", 1, "launches", "heads_probes"), 5),
            (("heads", 1, "launches", "prompt_heads"), 1759),
            (("probes", 0, "ns"), True),
            (("probes", 2, "tokens"), 16676),
            (("probes",), phases[0]["probes"][:-1]),
            (("probes",), phases[0]["probes"] * 2),
        ]:
            d = deepcopy(phases[0])
            row = d
            for key in path[:-1]:
                row = row[key]
            row[path[-1]] = bad
            with self.subTest(path=path):
                self.assertRaises(ValueError, b.variants, d, True)

    def test_channel_arms(self):
        self.assertRaises(ValueError, b.phases, True, False, True)
        self.assertRaises(ValueError, b.options, False, True, True)
        self.assertEqual(
            b.options(False, channels=True),
            (*b.options(False, True), "--qsa-channel-blocks"),
        )
        rows = []
        for i in b.INDICES:
            d = worker(i)
            d["channels"] = [x for x in d.pop("decay") if x["policy"] != "inline"]
            d["probes"] = [
                {"tokens": n, "ns": 11}
                for n in dict.fromkeys(
                    b.pf.LENGTHS[k] for k in b.pf.order(i) if b.pf.LENGTHS[k] > 6144
                )
            ] * 2
            order = b.policies(i, channels=True)
            self.assertEqual(order, b.policies(7 - i, channels=True)[::-1])
            for row, label in zip(d["channels"], order, strict=True):
                stats = b.launches(i, label)
                row.update(policy=label, launches=stats)
                name = "attend_channels" if label == "channels" else "attend_grouped"
                n = 27 if i in (0, 7) else 26
                self.assertEqual(stats[name], n * 10)
                self.assertEqual(stats["fused_delta_panels"], (n + 10) * 30)
                self.assertEqual(stats["heads_probes"], 4)
                self.assertEqual(len([v for v in stats if v.startswith("attend_")]), 1)
            rows.append(d)
        for group in b.aggregate(rows, channels=True).values():
            self.assertEqual(group["cases"]["cut"]["channels"]["median_ms"], 5e-6)
            self.assertEqual(group["suite"]["combined"]["answer_tokens"], 24)
        for path, bad in [
            (("channels", 0, "policy"), "channels"),
            (("channels", 1, "launches", "attend_channels"), 260),
            (("channels", 1, "launches", "attend_grouped"), 270),
            (("channels", 0, "launches", "heads_probes"), 1),
            (("channels", 1, "proof"), "no"),
            (("channels", 1, "complete", 0, "cache"), "no"),
            (("probes",), rows[0]["probes"][:-1]),
        ]:
            d = deepcopy(rows[0])
            item = d
            for k in path[:-1]:
                item = item[k]
            item[path[-1]] = bad
            with self.subTest(path=path):
                self.assertRaises(ValueError, b.variants, d, channels=True)

    def test_grouped_arms(self):
        self.assertRaises(ValueError, b.phases, True, True)
        self.assertEqual(
            b.options(False, True),
            ("--grouped-query-prefill", "--prompt-heads", "--delta-panels"),
        )
        rows = []
        for i in b.INDICES:
            d = worker(i)
            d["qsa"] = d.pop("decay")
            d["probes"] = [
                {"tokens": n, "ns": 3301}
                for n in dict.fromkeys(
                    b.pf.LENGTHS[k] for k in b.pf.order(i) if b.pf.LENGTHS[k] > 6144
                )
            ]
            order = b.policies(i, grouped=True)
            self.assertEqual(order, b.policies(7 - i, grouped=True)[::-1])
            for row, label in zip(d["qsa"], order, strict=True):
                calls = b.launches(i, label)
                row.update(policy=label, launches=calls)
                n = 27 if i in (0, 7) else 26
                self.assertEqual(
                    calls["attend_sparse" if label == "sparse" else "attend_grouped"],
                    n * 10,
                )
                self.assertEqual(calls["prompt_mix32"], n * 81)
                self.assertEqual(
                    calls.get("prompt_heads", 0),
                    (n - 5) * 80 if label == "combined" else 0,
                )
                self.assertEqual(
                    calls[
                        "fused_delta_panels"
                        if label == "combined"
                        else "fused_delta_prepare"
                    ],
                    (n + 10) * 30,
                )
            rows.append(d)
        for group in b.aggregate(rows, grouped=True).values():
            self.assertEqual(group["cases"]["cut"]["grouped"]["median_ms"], 7e-6)
            self.assertEqual(group["suite"]["combined"]["answer_tokens"], 24)
        for path, bad in [
            ((1, "policy"), "combined"),
            ((2, "launches", "attend_grouped"), 269),
            ((0, "launches", "attend_sparse"), True),
            ((1, "launches", "fused_delta_panels"), 1110),
            ((2, "launches", "heads_probes"), 0),
            ((2, "proof"), "x"),
            ((1, "complete", 1, "cache"), "x"),
        ]:
            d = deepcopy(rows[0])
            entry = d["qsa"]
            for key in path[:-1]:
                entry = entry[key]
            entry[path[-1]] = bad
            with self.subTest(path=path):
                self.assertRaises(ValueError, b.variants, d, False, True)

    def test_stats(self):
        rows = list(map(worker, b.INDICES))
        for group in b.aggregate(rows).values():
            self.assertEqual(group["suite"]["external"]["answer_tokens"], 24)
            self.assertEqual(group["suite"]["inline"]["first_ms"], [56e-6, 56e-6])
            self.assertEqual(group["cases"]["pp1"]["panels"]["median_ms"], 5e-6)
            self.assertEqual(group["suite"]["panels"]["complete_s"], [48e-9, 48e-9])
        self.assertRaises(ValueError, b.aggregate, rows[:3])
        rows[1]["answer"]["4096-table"]["tokens"] = 7
        for row in rows[1]["decay"]:
            row["proof"] = b.proof(rows[1])
        self.assertRaises(ValueError, b.aggregate, rows)


if __name__ == "__main__":
    unittest.main()
