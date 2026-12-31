"""Check route pairing, weights and rejection of altered model records."""

import copy
import unittest

import check as c

ev = c.ev


class Audit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = c.OUT
        cls.manifest = ev.read(c.OUT / "manifest.json")
        cls.single = ev.read(c.OUT / "single.json")
        cls.anchors = ev.read(ev.OUT.parent / "hf-mx-operands/3-staged.json")
        cls.refs = ev.read(ev.OUT.parent / "holdout/reference.json")
        cls.answers = ev.read(c.OUT / "score.json")
        cls.w3 = ev.read(ev.OUT.parent / "expert-answers/ring-mid-draft.json")[
            "answers"
        ]

    def test_bilingual_units(self):
        base = self.refs["results"]
        b = copy.deepcopy(base)
        x = copy.deepcopy(base)
        for i in (250, 251):
            b[i]["correct"] = False
            x[i]["correct"] = True
        report = c.joined(b, x)
        self.assertEqual(report["gained"], 2)
        self.assertEqual(report["paired_flips_p"], 1.0)
        b[252]["correct"] = False
        x[252]["correct"] = True
        self.assertEqual(c.joined(b, x)["paired_flips_p"], 0.5)
        self.assertEqual(c.joined(base, base)["same"], 450)

    def test_routes(self):
        meta = c.micro(self.single, self.manifest, self.anchors)
        self.assertEqual(meta["rotate"]["rows"], 128)
        for key in ("ids", "order", "timings_us"):
            bad = copy.deepcopy(self.single)
            case = bad["series"][0]["cases"]["rotate"]
            if key == "ids":
                case[key][1] = case[key][0]
            elif key == "order":
                case[key].pop()
            else:
                case[key]["single"][0] = -1
            with self.assertRaises(ValueError):
                c.micro(bad, self.manifest, self.anchors)

    def test_boundaries(self):
        data = ev.read(c.OUT / "bounds.json")
        self.assertEqual(c.boundaries(data, self.manifest)["replays"], 96)
        damaged = copy.deepcopy(data)
        damaged["full"]["prefill"].pop("32768")
        with self.assertRaises(ValueError):
            c.boundaries(damaged, self.manifest)
        damaged = copy.deepcopy(data)
        damaged["full"]["oracle"]["matrices"].pop()
        with self.assertRaises(ValueError):
            c.boundaries(damaged, self.manifest)
        for tool in data["sanitizers"]:
            damaged = copy.deepcopy(data)
            damaged["sanitizers"][tool]["summary"] = "skipped"
            with self.subTest(tool=tool), self.assertRaises(ValueError):
                c.boundaries(damaged, self.manifest)

    def test_manifest(self):
        self.assertEqual(c.weights(self.manifest)["bytes"], 15 << 30)
        for key in ("sources", "layer", "bits", "sha256"):
            bad = copy.deepcopy(self.manifest)
            bad[1][key] = bad[0][key] if key in ("layer", "sha256") else None
            with self.assertRaises(ValueError):
                c.weights(bad)

    def test_prefixes(self):
        item = {"length": 6, "task": "ko"}
        case = {"checked": [3, 2], "drafted": [4, 2], "accepted": [3, 0]}
        c.proposal(case, item)
        for key, values in (
            ("drafted", [8, 2]),
            ("checked", [1, 2]),
            ("checked", [4]),
            ("accepted", [3, 1]),
            ("accepted", [True, 0]),
        ):
            with self.subTest(field=key), self.assertRaises(ValueError):
                c.proposal(case | {key: values}, item)
        tail = {
            "checked": [7, 7, 7, 5],
            "drafted": [7, 7, 7, 5],
            "accepted": [7, 7, 7, 5],
        }
        c.proposal(tail, {"length": 32, "task": "kmmlu"})
        with self.assertRaises(ValueError):
            c.proposal(tail, {"length": 32, "task": "en"})

    def test_mtp(self):
        sample = ev.read(self.folder / "mtp-smoke.json")
        ctrl = ev.read(self.folder / "smoke.json")
        c.mtp_smoke(sample, ctrl)
        sample["proof"][0]["output"] = "f" * 64
        with self.assertRaises(ValueError):
            c.mtp_smoke(sample, ctrl)
        candidate = ev.read(self.folder / "mtp.json")
        c.mtp_answers(candidate, self.answers)
        for name, value in (
            ("index", 2),
            ("prompt", 0),
            ("seconds", float("inf")),
            ("digest", "c" * 64),
        ):
            altered = copy.deepcopy(candidate)
            altered["rows"][0][name] = value
            with self.subTest(field=name), self.assertRaises(ValueError):
                c.mtp_answers(altered, self.answers)
        candidate["preflight"]["prefixes"] = 34
        with self.assertRaises(ValueError):
            c.mtp_answers(candidate, self.answers)

    def test_replay(self):
        source = ev.read(c.OUT / "smoke.json")
        self.assertGreater(c.parity(source, self.refs, self.w3)["logits"], 0)
        for field in ("output", "cache", "total_ns"):
            bad = copy.deepcopy(source)
            bad["timed"][0][field] = 0
            with self.assertRaises(ValueError):
                c.parity(bad, self.refs, self.w3)
        source["proofs"][1][0]["proof"]["logits"] = "0" * 64
        with self.assertRaises(ValueError):
            c.parity(source, self.refs, self.w3)

    def test_execution_orders(self):
        rows = [
            ("two", "usual", 12, 6),
            ("two", "usual", 4, 6),
            ("two", "later", 4, 5),
            ("other", "later", 6, 6),
        ]
        t = c.schedule_times(rows)
        self.assertEqual(t["two"]["usual"]["reduction"], 0.25)
        self.assertEqual(t["two"]["usual"]["faster"], 1)
        self.assertEqual(t["two"]["later"]["reduction"], -0.25)
        self.assertEqual(t["other"]["later"]["faster"], 0)
        self.assertIsNone(t["continued"]["later"]["reduction"])
        with self.assertRaises(ValueError):
            c.schedule_times(rows + [("two", "swapped", 4, 6)])

    def test_letters(self):
        deferred = ev.read(self.folder / "letter.json")
        mtp = ev.read(self.folder / "mtp.json")
        out = c.letter(deferred, self.answers, mtp)
        self.assertEqual(out["timed"], 1400)
        self.assertEqual(out["short"]["later_checked"], 0)
        two = out["by_order"]["two"]
        for key in ("usual", "later"):
            self.assertEqual(two[key]["pairs"], out["short"]["n"])
            self.assertAlmostEqual(
                sum(m[key] for m in two.values()), 2 * out["short"][key]
            )
        self.assertEqual(sum(m["faster"] for m in two.values()), out["two_faster"])
        self.assertEqual(out["other"]["n"] + out["letter"]["n"], 450)
        self.assertGreater(out["continued"]["n"], 0)
        for name, value in (
            ("seconds", float("nan")),
            ("policy", "switched"),
            ("first", -1),
            ("digest", "e" * 64),
            ("primed", None),
            ("accepted", []),
        ):
            x = copy.deepcopy(deferred)
            sample = next(
                row["samples"][0] for row in x["rows"] if row["samples"][0]["accepted"]
            )
            sample[name] = value
            with self.subTest(field=name), self.assertRaises(ValueError):
                c.letter(x, self.answers, mtp)
        x = copy.deepcopy(deferred)
        x["rows"][42]["samples"].pop()
        with self.assertRaises(ValueError):
            c.letter(x, self.answers, mtp)
        with self.assertRaises(ValueError):
            c.proposal(
                {"drafted": [1], "checked": [1], "accepted": [0]},
                {"length": 2, "task": "ko"},
                start=2,
            )

    def test_clocks(self):
        e = ev.read(self.folder / "expanded.json")
        p = ev.read(self.folder / "mtp.json")
        n = len(self.answers["results"])
        self.assertEqual(n, 450)
        for i in range(n):
            e["rows"][i]["seconds"] = 2
            p["rows"][i]["seconds"] = 0.5
        base = self.answers | {"seconds": [1] * n}
        group = c.clocks(base, e, p)
        self.assertEqual(group["all"]["scalar_faster"], 450)
        self.assertEqual(group["ko"]["mtp_ratio"], 2)
        self.assertEqual(group["kmmlu"]["clocks"]["mtp"]["p95_ms"], 500)
        # 22 slow measurements fall above the 95th percentile, 23 include it.
        for item in p["rows"][:22]:
            item["seconds"] = 3
        self.assertEqual(c.clocks(base, e, p)["all"]["clocks"]["mtp"]["p95_ms"], 500)
        p["rows"][22]["seconds"] = 3
        case = c.clocks(base, e, p)["all"]
        self.assertEqual(case["clocks"]["mtp"]["p95_ms"], 3000)
        self.assertEqual(case["mtp_faster"], 427)
        with self.assertRaises(ValueError):
            c.clocks(base, e, p | {"rows": p["rows"][:-1]})
        p["rows"][0]["seconds"] = float("nan")
        with self.assertRaises(ValueError):
            c.clocks(base, e, p)

    def test_reference_logs(self):
        ref, w3 = c.references()
        self.assertEqual(ref["results"], self.refs["results"])
        self.assertEqual(w3, self.w3)

    def test_full_reference(self):
        d = ev.read(self.folder / "expanded.json")
        control = c.expansion(d, self.answers)
        self.assertEqual(control["requests"], 450)
        self.assertEqual(
            control["tokens"], sum(x["length"] for x in self.answers["results"])
        )
        for field, value in (
            ("index", False),
            ("prompt", 0),
            ("seconds", 0),
            ("digest", "a" * 64),
        ):
            bad = copy.deepcopy(d)
            bad["rows"][0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                c.expansion(bad, self.answers)
        del d["rows"][-1]
        with self.assertRaises(ValueError):
            c.expansion(d, self.answers)

    def test_paired_caches(self):
        d = copy.deepcopy(self.answers)
        c.quality(d, self.refs, self.w3)
        d["expanded"][0]["result"]["logits_sha256"] = "f" * 64
        with self.assertRaises(ValueError):
            c.quality(d, self.refs, self.w3)
        d = copy.deepcopy(self.answers)
        d["prompts"][0] += 1
        with self.assertRaises(ValueError):
            c.quality(d, self.refs, self.w3)
        d = copy.deepcopy(self.answers)
        d["cache"][next(i for i, row in enumerate(d["cache"]) if row)]["keys"][
            "elements"
        ] += 1
        with self.assertRaises(ValueError):
            c.quality(d, self.refs, self.w3)


if __name__ == "__main__":
    unittest.main()
