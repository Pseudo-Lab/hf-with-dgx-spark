"""Run the CLI loader contract without importing torch, kernels or huggingface_hub."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_hf_spark as cli


class Loader(unittest.TestCase):
    def setUp(self):
        self.rev = "f" * 40
        self.staged = {
            k: (cli.hub.ORG + "/" + k, Path("/example") / k / self.rev, 7)
            for k in cli.ORDER
        }
        self.mods = {
            k: SimpleNamespace(
                __file__=p / "build" / cli.hub.VARIANT / "__init__.py",
                **{cli.hub.NAMES[k]: lambda: None},
            )
            for k, (_, p, _) in self.staged.items()
        }
        self.k = cli.ORDER[0]
        self.get = Mock(side_effect=lambda repo, **_: self.mods[repo.split("/")[-1]])

    def test_pins(self):
        for pin, value in (("version", 1), ("revision", self.rev)):
            load = cli.Loader(self.staged, pin, self.get)
            for k in cli.ORDER:
                self.assertIs(load(k), self.mods[k])
                repo = self.staged[k][0]
                self.get.assert_called_with(
                    repo, trust_remote_code=[repo], **{pin: value}
                )
            self.assertEqual(load.calls, list(cli.ORDER))
            with self.assertRaises(ValueError):
                load(self.k)

    def test_refuse_before_import(self):
        load = cli.Loader(self.staged, "revision", self.get)
        with self.assertRaises(ValueError):
            load("other")
        _, path, n = self.staged[self.k]
        for repo, snapshot in (
            ("other/" + self.k, path),
            (cli.hub.ORG + "/" + self.k, path / "main"),
        ):
            self.staged[self.k] = (repo, snapshot, n)
            with self.assertRaises(ValueError):
                load(self.k)
        self.get.assert_not_called()

    def test_import_path_and_export(self):
        load = cli.Loader(self.staged, "version", self.get)
        mod = self.mods[self.k]
        path = mod.__file__
        mod.__file__ = "/example/__init__.py"
        with self.assertRaises(ValueError):
            load(self.k)
        mod.__file__ = path
        setattr(mod, cli.hub.NAMES[self.k], None)
        with self.assertRaises(ValueError):
            load(self.k)
        self.assertEqual(load.calls, [])

    def test_provenance(self):
        counts = cli.metadata(self.staged, self.rev)
        self.assertEqual(sum(counts.values()), 28)
        with self.assertRaises(ValueError):
            cli.metadata(self.staged, "0" * 40)
        del self.staged[self.k]
        with self.assertRaises(ValueError):
            cli.metadata(self.staged, self.rev)

    def test_audit(self):
        dt = {
            "build": {self.k: {"kernel": {"commit": self.rev}}},
            "hub": {
                "namespace": cli.hub.ORG,
                "loaded": list(cli.ORDER),
                "pin": "version",
                "revision": self.rev,
                "offline": True,
                "preflight": True,
                "counts": cli.metadata(self.staged, self.rev),
                "sources": {
                    p.relative_to(cli.ROOT).as_posix(): "e" * 64 for p in cli.FILES
                },
            },
        }
        cli.settings(dt, "bf16", False)
        for k, v in {
            "offline": False,
            "loaded": cli.ORDER[:-1],
            "pin": "revision",
            "revision": "2" * 40,
            "counts": {},
            "preflight": False,
            "sources": {},
        }.items():
            with self.subTest(key=k), self.assertRaises(ValueError):
                cli.settings(dt | {"hub": dt["hub"] | {k: v}}, "bf16", False)


if __name__ == "__main__":
    unittest.main()
