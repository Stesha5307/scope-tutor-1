"""End-to-end tests in isolated, temporary research roots with synthetic content."""

import json
import tempfile
import unittest
from hashlib import sha1
from pathlib import Path
from unittest.mock import patch

from scripts.data_store import artifact_bytes, load_development
from scripts.fetch_mathdial import RECEIPT, SETTINGS, validate_metadata, verify_blob
from scripts.mathdial import digest, encode
from scripts.prepare_data import build, verify
from tests.test_mathdial import fixture


def metadata(data):
    return {
        "id": SETTINGS["id"], "sha": SETTINGS["revision"],
        "cardData": {"license": "cc-by-4.0"},
        "siblings": [
            {"rfilename": "test.jsonl"},
            {"rfilename": "train.jsonl", "size": len(data),
             "blobId": sha1(f"blob {len(data)}\0".encode() + data).hexdigest()},
        ],
    }


class SourceTest(unittest.TestCase):
    def test_tracked_receipt_matches_protocol_without_reading_corpus(self):
        lock = json.loads(RECEIPT.read_bytes())
        self.assertEqual(lock["revision"], SETTINGS["revision"])
        self.assertEqual(lock["settings_sha256"], digest(encode(SETTINGS)))
        report = lock["statistics"]
        self.assertEqual(report["cross_split_conflicts"], 0)
        partitions = report["splits"]
        self.assertEqual(set(partitions), {"train", "prompt", "selection", "test"})
        self.assertEqual(report["groups"], sum(part["groups"] for part in partitions.values()))
        self.assertEqual(report["source_rows"], sum(report["excluded"].values()) +
                         sum(part["rows"] for part in partitions.values()))
        self.assertEqual(set(lock["files"]), {"test/exclusions.jsonl"} | {
            f"{stage}/{kind}.jsonl" for stage in partitions
            for kind in ("records", "references", "manifest")
        })
        for sha in [lock["source_sha256"], *lock["files"].values()]:
            self.assertRegex(sha, "^[a-f0-9]{64}$")

    def test_source_identity_and_checksum(self):
        meta = metadata(b"abc")
        entry = validate_metadata(meta)
        self.assertEqual(entry["rfilename"], "train.jsonl")
        verify_blob(entry, b"abc")
        for wrong in (b"abd", b"ab"):
            with self.assertRaises(ValueError):
                verify_blob(entry, wrong)
        for change in ({"sha": "main"}, {"cardData": {"license": "other"}},
                       {"id": "wrong"}, {"siblings": [{"rfilename": "test.jsonl"}]}):
            with self.assertRaises(ValueError):
                validate_metadata(meta | change)

    def test_export_is_whitelisted_and_ids_reconcile(self):
        files, receipt = artifact_bytes(fixture(), SETTINGS)
        self.assertNotIn(b"hidden-key", receipt)
        all_rows = []
        group_sets = []
        for part in ("train", "prompt", "selection", "test"):
            records = files[f"{part}/records.jsonl"]
            self.assertNotIn(b"hidden-key", records)
            self.assertNotIn(b"hidden-tag", records)
            expected = {"question", "student_work", "group_id", "record_id"}
            if part == "train":
                expected.add("turns")
            ids = set()
            for line in records.splitlines():
                record = json.loads(line)
                self.assertEqual(record.keys(), expected)
                ids.add(record["record_id"])
            manifest = [json.loads(line) for line in files[f"{part}/manifest.jsonl"].splitlines()]
            self.assertEqual(ids, {row["record_id"] for row in manifest})
            all_rows.extend(row["row"] for row in manifest)
            group_sets.append({row["group_id"] for row in manifest})
        self.assertEqual(sorted(all_rows), list(range(1, 41)))
        self.assertEqual(len(set.union(*group_sets)), sum(map(len, group_sets)))


class SealingTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        for folder in ("configs", "data/splits", "data/processed", "data/raw/mathdial"):
            (self.root / folder).mkdir(parents=True)
        self.raw = self.root / "data/raw/mathdial/train.jsonl"
        self.raw.write_bytes(fixture())
        self.raw.with_name("source.json").write_bytes(encode({
            "revision": SETTINGS["revision"], "metadata": validate_metadata(metadata(fixture())),
            "license": "cc-by-4.0", "sha256": digest(fixture()),
        }))
        self.dev = self.root / SETTINGS["development_dir"]
        self.sealed = self.root / SETTINGS["sealed_dir"]

    def test_round_trip_and_holdout_isolation(self):
        result = build(self.root)
        self.assertEqual(verify(self.root), result)
        self.assertEqual(self.sealed.stat().st_mode & 0o777, 0)
        self.assertEqual(self.raw.stat().st_mode & 0o777, 0)
        for stage, count in (("train", 28), ("prompt", 3), ("selection", 3)):
            self.assertEqual(len(load_development(stage, root=self.root)), count)
        for value in ("test", "test.jsonl", "../sealed", "prompt/../../raw", str(self.sealed)):
            with self.assertRaises(PermissionError):
                load_development(value, root=self.root)
        with patch("scripts.prepare_data.read_verified_source") as reader:
            with self.assertRaises(FileExistsError):
                build(self.root)
            reader.assert_not_called()
        log = (self.root / "data/splits/access.jsonl").read_bytes()
        self.assertEqual(log.count(b"denied_unknown_stage"), 5)
        self.assertNotIn(b"hidden-key", log)
        self.assertTrue(all(not (self.dev / k / "test.jsonl").exists()
                            for k in ("train", "prompt", "selection")))

    def test_file_substitution_and_lock_tampering(self):
        build(self.root)
        path = self.dev / "prompt/records.jsonl"
        path.chmod(0o600)
        path.write_bytes(b"{}\n")
        with self.assertRaisesRegex(ValueError, "checksum"):
            load_development("prompt", root=self.root)
        path.unlink()
        path.symlink_to(self.dev / "selection/records.jsonl")
        with self.assertRaises(PermissionError):
            load_development("prompt", root=self.root)
        (self.root / "configs/mathdial.lock.json").write_bytes(b"{}")
        with self.assertRaisesRegex(ValueError, "receipts differ"):
            verify(self.root)

    def test_refuse_source_change_or_repartition(self):
        self.raw.write_bytes(fixture() + b"{}\n")
        with self.assertRaisesRegex(ValueError, "size mismatch"):
            build(self.root)
        self.assertFalse(self.sealed.exists())
        self.raw.write_bytes(fixture())
        (self.root / "configs/mathdial.lock.json").write_bytes(b"{}")
        with self.assertRaisesRegex(ValueError, "regenerated split"):
            build(self.root)
        self.assertFalse(self.sealed.exists())
