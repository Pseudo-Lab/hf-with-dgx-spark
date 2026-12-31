"""Check local package selection with a synthetic build, the standard library only."""

import base64
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import check_hf_batches as batches
import check_hf_file_limit as limit
import check_hf_interrupt as interrupt
import check_hf_snapshot as snap
import check_hf_upload as upload
import check_krew_release as release


class SnapshotTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for name in snap.NAMES:
            self.make(name)

    def make(self, name):
        folder = self.root / name
        slug = name.replace("-", "_")
        src = folder / "torch-ext" / slug
        variant = folder / "build" / "torch-cuda"
        repo = f"{snap.ORG}/{name}"
        backend = {"type": "cuda"}
        if name != "gb10-rmsnorm-gated":
            backend["archs"] = ["12.1"]
        src.mkdir(parents=True)
        variant.mkdir(parents=True)
        (folder / "build.toml").write_text(
            f'[general]\nname="{name}"\nversion=1\nlicense="Apache-2.0"\n'
            f'[general.hub]\nrepo-id="{repo}"\n'
        )
        (folder / "CARD.md").write_text("{{ repo_id }} v{{ version }}\n")
        (folder / "build/CARD.md").write_text(repo + " v1")
        for parent in (folder, folder / "build"):
            (parent / "benchmarks").mkdir()
            (parent / "benchmarks/benchmark.py").write_text("# workload")
        payload = {
            "__init__.py": b"# module",
            "_ops.py": b"# ops",
            "symbols.json": b"{}",
        }
        for key, data in payload.items():
            (variant / key).write_bytes(data)
        (src / "__init__.py").write_bytes(payload["__init__.py"])
        (variant / "__pycache__").mkdir()
        (variant / "__pycache__/ignored.pyc").write_bytes(b"not an artifact")
        digest = {
            k: base64.b64encode(hashlib.sha256(v).digest()).decode()
            for k, v in payload.items()
        }
        meta = {
            "name": name,
            "version": 1,
            "license": "Apache-2.0",
            "build-layout": "files",
            "backend": backend,
            "provenance": {
                "kernel": {"commit": "b" * 40, "dirty": False},
                "kernel-builder": {"commit": snap.BUILDER, "dirty": False},
            },
            "digest": {"algorithm": "sha256", "files": digest},
        }
        self.folder = folder
        self.variant = variant
        self.meta = meta
        self.record()

    def record(self):
        (self.variant / "metadata.json").write_text(json.dumps(self.meta))

    def test_batch_boundaries(self):
        for files, replicas, split, first in (
            (8, 125, 16, 999),
            (35, 32, 5, 972),
            (46, 24, 3, 987),
        ):
            with self.subTest(files=files):
                self.assertEqual(
                    batches.interrupted(files + 1, replicas),
                    ((1000, split), (first, 0)),
                )
                self.assertEqual(
                    batches.interrupted(files + 1, 1), ((files + 1, 0),) * 2
                )
        self.assertEqual(batches.interrupted(1000, 1), ((1000, 0),) * 2)
        with self.assertRaises(ValueError):
            batches.interrupted(1001, 1)

    def test_cache(self):
        files = snap.stage(self.root, self.root / "cache")
        self.assertEqual(set(files), set(snap.NAMES))
        for repo, snapshot, n in files.values():
            self.assertEqual(
                snapshot.parents[1].name, "kernels--" + repo.replace("/", "--")
            )
            self.assertEqual(
                (snapshot.parents[1] / "refs/v1").read_text(), snapshot.name
            )
            self.assertEqual((snapshot / "README.md").read_text(), repo + " v1")
            self.assertEqual(n, 6)
            self.assertFalse(list(snapshot.rglob("*.pyc")))

    def test_modified_sources(self):
        paths = [
            self.folder / "CARD.md",
            self.folder / "benchmarks/benchmark.py",
            next((self.folder / "torch-ext").glob("*/__init__.py")),
            self.variant / "_ops.py",
        ]
        for path in paths:
            with self.subTest(file=path.name):
                data = path.read_bytes()
                path.write_bytes(b"stale")
                with self.assertRaisesRegex(ValueError, "Rebuild|Digest mismatch"):
                    snap.package(self.folder)
                path.write_bytes(data)

    def test_unknown_files(self):
        (self.variant / "extra.py").write_bytes(b"")
        with self.assertRaisesRegex(ValueError, "Stale"):
            snap.package(self.folder)
        self.meta["digest"]["files"]["../extra.py"] = "x"
        self.record()
        with self.assertRaisesRegex(ValueError, "digest list"):
            snap.package(self.folder)

    def test_dirty_or_mixed(self):
        self.meta["provenance"]["kernel"]["dirty"] = True
        self.record()
        with self.assertRaisesRegex(ValueError, "Dirty"):
            snap.package(self.folder)
        self.meta["provenance"]["kernel"] = {"commit": "a" * 40, "dirty": False}
        self.record()
        with self.assertRaisesRegex(ValueError, "different commits"):
            snap.stage(self.root, self.root / "cache")

    def test_repo_and_architecture(self):
        self.meta["backend"]["archs"] = ["12.0"]
        self.record()
        with self.assertRaisesRegex(ValueError, "Unexpected variant"):
            snap.package(self.folder)
        cfg = self.folder / "build.toml"
        cfg.write_text(cfg.read_text().replace(snap.ORG, "other"))
        with self.assertRaisesRegex(ValueError, "Different repository"):
            snap.package(self.folder)

    def test_upload_matrix(self):
        cases = upload.matrix(self.root, self.root / "work")
        for name, (_, before, after) in cases.items():
            self.assertEqual((len(before), len(after)), (6, 4))
            self.assertEqual([p for p in before if not p.endswith(".pyc")], after)
            self.assertEqual(
                [p.name for p in (self.root / name).rglob("*.pyc")], ["ignored.pyc"]
            )
        self.assertIn("__pycache__", upload.fixture(cases, False))
        self.assertNotIn("__pycache__", upload.fixture(cases, True))

    def test_unknown_archive(self):
        archive = self.root / "source.tar.gz"
        archive.write_bytes(b"not approved")
        with self.assertRaisesRegex(ValueError, "reviewed"):
            upload.run(archive, {}, self.root)

    def prepare_release(self):
        data = snap.read(snap.PACKAGES / self.folder.name / "LICENSE")
        (self.folder / "LICENSE").write_bytes(data)
        header = "---\nlibrary_name: kernels\nlicense: apache-2.0\n---\n"
        for card in (self.folder / "CARD.md", self.folder / "build/CARD.md"):
            card.write_text(header + card.read_text())
        (self.variant / "__pycache__/ignored.pyc").unlink()
        (self.variant / "__pycache__").rmdir()

    def test_release_files_and_notice(self):
        self.prepare_release()
        (self.folder / "NOTICE").write_text("reviewed notice")
        (self.folder / "model.safetensors").write_bytes(b"out of scope")
        dst = self.root / "preview"
        repo = f"{snap.ORG}/{self.folder.name}"
        summary = release.plan(self.root, "b" * 40, [self.folder.name], dst)
        for ref, count in (("main", 3), ("v1", 8)):
            folder = dst / repo / ref
            self.assertEqual((folder / "NOTICE").read_text(), "reviewed notice")
            self.assertEqual(
                (folder / "LICENSE").read_bytes(),
                (self.folder / "LICENSE").read_bytes(),
            )
            self.assertFalse((folder / "model.safetensors").exists())
            files = {
                p.relative_to(folder).as_posix(): p.read_bytes()
                for p in folder.rglob("*")
                if p.is_file()
            }
            self.assertEqual(len(files), count)
            self.assertEqual(
                release.inventory(files), summary["repositories"][repo][ref]
            )
        with self.assertRaises(FileExistsError):
            release.plan(self.root, "b" * 40, [self.folder.name], dst)

    def test_release_rejects_stale_or_unreviewed_files(self):
        self.prepare_release()
        dst = self.root / "preview"
        with self.assertRaisesRegex(ValueError, "Rebuild"):
            release.plan(self.root, "a" * 40, [self.folder.name], dst)
        for path in (
            self.variant / "__pycache__/stale.pyc",
            self.folder / "build/extra/other.py",
            self.folder / "benchmarks/benchmark_old.py",
        ):
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(b"not in the inventory")
            with self.assertRaisesRegex(ValueError, "Review files"):
                release.plan(self.root, "b" * 40, [self.folder.name], dst)
            path.unlink()
        self.assertFalse(dst.exists())

    def test_release_requires_reviewed_license_and_card(self):
        self.prepare_release()
        notice = self.folder / "NOTICE"
        notice.symlink_to(self.folder / "LICENSE")
        with self.assertRaisesRegex(ValueError, "linked"):
            release.preview(self.folder, "b" * 40)
        notice.unlink()
        (self.folder / "LICENSE").write_text("placeholder")
        with self.assertRaisesRegex(ValueError, "LICENSE"):
            release.preview(self.folder, "b" * 40)
        for card in (self.folder / "CARD.md", self.folder / "build/CARD.md"):
            card.write_text(card.read_text().replace("apache-2.0", "other"))
        with self.assertRaisesRegex(ValueError, "card metadata"):
            release.preview(self.folder, "b" * 40)

    def test_links(self):
        p = self.variant / "symbols.json"
        p.rename(self.root / "elsewhere")
        p.symlink_to(self.root / "elsewhere")
        with self.assertRaisesRegex(ValueError, "linked"):
            snap.package(self.folder)


class CommitTests(unittest.TestCase):
    """Check the loopback fixture itself with no compiler or socket required."""

    def setUp(self):
        self.delete = {"key": "deletedFile", "value": {"path": "old.py"}}
        self.add = {"key": "file", "value": {"path": "new.py", "content": "eA=="}}

    @staticmethod
    def payload(*entries):
        return b"\n".join(
            json.dumps(item).encode() for item in ({"key": "header"}, *entries)
        )

    def test_paginated_listing_stops_on_error(self):
        hub = limit.CountedHub(limit.fill(3), page_size=2, reject_page=("v1", 2))
        path = interrupt.API + "/tree/v1"
        code, page = hub.respond("GET", path, b"")
        self.assertEqual(code, 200)
        self.assertEqual([p["type"] for p in page], ["directory", "file", "file"])
        self.assertEqual(hub.next_page, 2)
        code, _ = hub.respond("GET", path, b"", "page=2")
        self.assertEqual(code, 400)
        self.assertFalse(hub.requests)

    def test_limit_server_keeps_previous_contents(self):
        hub = limit.CountedHub(limit.fill(limit.LIMIT))
        original = hub.files["v1"].copy()
        self.assertEqual(hub.commit("v1", self.payload(self.add))[0], 400)
        self.assertEqual(hub.files["v1"], original)
        self.assertEqual(hub.requests, [("v1", limit.LIMIT + 1)])
        self.assertEqual(hub.commits, [])

    def test_stop_and_retry(self):
        hub = interrupt.Hub({"old.py": b"retire"})
        hub.fail = 1
        data = self.payload(self.delete, self.add)
        self.assertEqual(hub.commit("v1", data)[0], 400)
        self.assertEqual(hub.files["v1"], {"old.py": b"retire"})
        self.assertEqual(hub.commits, [])
        hub.fail = None
        self.assertEqual(hub.commit("v1", data)[0], 200)
        self.assertEqual(hub.files["v1"], {"new.py": b"x"})
        self.assertEqual(hub.commits, [("v1", 2)])

    def test_reject_invalid_batch(self):
        hub = interrupt.Hub({"old.py": b"retire"})
        with self.assertRaisesRegex(ValueError, "Repeated path"):
            hub.commit("v1", self.payload(self.delete, self.delete))
        with self.assertRaisesRegex(ValueError, "Invalid batch"):
            hub.commit("v1", self.payload(*([self.add] * 1001)))
        self.assertEqual(hub.files["v1"], {"old.py": b"retire"})
        self.assertEqual(hub.commits, [])

    def test_changed_bytes_and_missing_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            old, new, groups = interrupt.example(Path(tmp), [3, 4], True)
        for complete in (old, new):
            self.assertEqual(interrupt.broken(old, new, complete, groups), [])
        current = new.copy()
        current[groups[0] + "data/0000.txt"] = b"unexpected"
        del current[groups[1] + "metadata.json"]
        self.assertEqual(interrupt.broken(old, new, current, groups), groups)


if __name__ == "__main__":
    unittest.main()
