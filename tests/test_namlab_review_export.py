"""Integrity and existing-file protection for review-packet export."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools/namlab"))
from export_input_review import BASELINE, export_review


class ReviewExport(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.project = Path(self.temp.name).resolve()
        self.run = self.project / "results/sample"
        (self.run / "visuals").mkdir(parents=True)
        image = b"fixture artifact bytes; no image decoding is performed"
        (self.run / "visuals/0001.png").write_bytes(image)
        self.values = {
            "summary.json": {"state": "completed", "sample_ids": ["0001"], "sample_images_checked": 1,
                "original_git_and_sources_unchanged": True, "all_input_ID_sets_equal_train": True,
                "all_sample_hierarchies_nested": True, "training_started": False,
                "labels_written": False, "cam_values_modified": False},
            "status.json": {"state": "completed"},
            "selection.json": {"ids": ["0001"]},
            "per_image.json": [{"id": "0001", "all_adjacent_pairs_nested": True, "region_counts_nondecreasing": True}],
            "resolved_inputs.json": {"baseline_commit": BASELINE, "code_commit": "a" * 40},
            "original_state.json": {"before": {}, "after": {}},
            "visuals/index.json": [{"id": "0001", "path": "visuals/0001.png",
                                   "sha256": hashlib.sha256(image).hexdigest()}]
        }
        for name, value in self.values.items():
            self.write(name, value)

    def write(self, name, value):
        (self.run / name).write_text(json.dumps(value), encoding="utf-8")

    def test_complete_packet_preserves_source_and_checksums(self):
        before = {p.relative_to(self.run).as_posix(): p.read_bytes() for p in self.run.rglob("*") if p.is_file()}
        path, digest = export_review(self.project, self.run)
        self.assertEqual(digest, hashlib.sha256(path.read_bytes()).hexdigest())
        with ZipFile(path) as archive:
            manifest = json.loads(archive.read("review_manifest.json"))
            self.assertFalse(manifest["visual_review_completed"])
            for name, record in manifest["files"].items():
                self.assertEqual(record["sha256"], hashlib.sha256(archive.read(name)).hexdigest())
                self.assertEqual(before[name], archive.read(name))
        self.assertEqual(before, {p.relative_to(self.run).as_posix(): p.read_bytes() for p in self.run.rglob("*") if p.is_file()})

    def test_modified_visual_stops_before_zip_creation(self):
        (self.run / "visuals/0001.png").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
            export_review(self.project, self.run)
        self.assertEqual(list((self.project / "results").glob("*.zip")), [])

    def test_existing_zip_is_preserved(self):
        path = self.project / "results/keep.zip"
        path.write_bytes(b"keep")
        with self.assertRaisesRegex(ValueError, "already exists"):
            export_review(self.project, self.run, path)
        self.assertEqual(path.read_bytes(), b"keep")

    def test_visual_path_cannot_leave_run(self):
        self.values["visuals/index.json"][0]["path"] = "visuals/../../outside.png"
        self.write("visuals/index.json", self.values["visuals/index.json"])
        with self.assertRaisesRegex(ValueError, "Unsafe artifact path"):
            export_review(self.project, self.run)

    def test_failed_run_is_not_packaged_as_success(self):
        self.values["status.json"]["state"] = "failed"
        self.write("status.json", self.values["status.json"])
        with self.assertRaisesRegex(ValueError, "did not complete"):
            export_review(self.project, self.run)


if __name__ == "__main__":
    unittest.main()
