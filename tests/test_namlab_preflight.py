"""Safety checks for preflight tools, using only temporary local Git repositories."""
import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools/namlab"))
import audit_server
import create_sibling


class PreflightSafety(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.parent = Path(self.temp.name).resolve()
        self.base = self.parent / "SBA-Net"
        self.dest = self.parent / "SBA-Net-NAMLab"
        subprocess.run(["git", "init", "-q", str(self.base)], check=True)
        self.run_git("-c", "user.name=Preflight Test", "-c", "user.email=test@example.invalid", "commit", "--allow-empty", "-qm", "fixture")
        self.head = self.run_git("rev-parse", "HEAD").strip()
        (self.base / "existing.txt").write_text("preserve existing file\n", encoding="utf-8")

    def run_git(self, *args):
        return subprocess.check_output(["git", "-C", str(self.base), *args], text=True)

    def test_dry_run_leaves_dirty_baseline_and_destination_untouched(self):
        before = self.run_git("status", "--porcelain=v1", "--untracked-files=all")
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(create_sibling.main(["--base", str(self.base), "--destination", str(self.dest), "--expected-base-head", self.head]), 0)
        self.assertFalse(self.dest.exists())
        self.assertEqual(before, self.run_git("status", "--porcelain=v1", "--untracked-files=all"))
        self.assertEqual((self.base / "existing.txt").read_text(), "preserve existing file\n")

    def test_existing_destination_is_rejected(self):
        self.dest.mkdir()
        (self.dest / "keep.txt").write_text("keep")
        with self.assertRaisesRegex(RuntimeError, "already exists"):
            create_sibling.validate(self.base, self.dest, self.head)
        self.assertEqual((self.dest / "keep.txt").read_text(), "keep")

    def test_nested_destination_and_changed_head_are_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "direct sibling"):
            create_sibling.validate(self.base, self.base / "NAMLab", self.head)
        with self.assertRaisesRegex(RuntimeError, "HEAD changed"):
            create_sibling.validate(self.base, self.dest, "0" * 40)

    def test_audit_reads_sources_without_executing_them(self):
        p = self.base / "core/train/make_cam.py"
        p.parent.mkdir(parents=True)
        p.write_text("raise RuntimeError('must never execute project code')\nDATA='/home/missing/data'\n")
        before = self.run_git("status", "--porcelain=v1", "--untracked-files=all")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(audit_server.main([str(self.base)]), 0)
        report = json.loads(buf.getvalue())
        self.assertTrue(report["read_only"])
        self.assertFalse(report["proposed_sibling"]["exists"])
        self.assertIsNotNone(report["sources"]["core/train/make_cam.py"]["sha256"])
        self.assertEqual(before, self.run_git("status", "--porcelain=v1", "--untracked-files=all"))
        self.assertFalse(self.dest.exists())

    def test_missing_baseline_reports_failure_without_creation(self):
        missing = self.parent / "missing"
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(audit_server.main([str(missing)]), 2)
        self.assertFalse(missing.exists())

    def test_url_credentials_are_redacted(self):
        text = audit_server.redact("https://person:secret@github.com/a/b?access_token=abc")
        self.assertNotIn("secret", text)
        self.assertNotIn("abc", text)


    def test_archive_manifest_fallback_does_not_restore_working_tree(self):
        from unittest.mock import patch
        import hashlib
        artifact = self.base / "results/frozen/weight.bin"
        artifact.parent.mkdir(parents=True)
        artifact.write_bytes(b"fixture weight")
        manifest = self.base / "docs/reproduction/20261203/run_artifacts.json"
        manifest.parent.mkdir(parents=True)
        manifest.write_text(json.dumps({"files": {"checkpoint": {
            "path": "results/frozen/weight.bin", "size": artifact.stat().st_size,
            "sha256": hashlib.sha256(artifact.read_bytes()).hexdigest()}}}), encoding="utf-8")
        self.run_git("add", "docs/reproduction/20261203/run_artifacts.json")
        self.run_git("-c", "user.name=Preflight Test", "-c", "user.email=test@example.invalid",
                     "commit", "-qm", "archive manifest fixture")
        archive_commit = self.run_git("rev-parse", "HEAD").strip()
        manifest.unlink()
        before = self.run_git("status", "--porcelain=v1", "--untracked-files=all")
        index_before = (self.base / ".git/index").read_bytes()
        with patch.object(audit_server, "BASELINE", archive_commit):
            result = audit_server.artifact_info(self.base, True)["checkpoint"]
        self.assertTrue(result["matches_historical_sha256"])
        self.assertTrue(result["historical_manifest_source"].startswith("git_object:"))
        self.assertFalse(manifest.exists())
        self.assertEqual(before, self.run_git("status", "--porcelain=v1", "--untracked-files=all"))
        self.assertEqual(index_before, (self.base / ".git/index").read_bytes())

    def test_experiment_records_are_valid_utf8_without_replacement_characters(self):
        paths = [ROOT / ".gitignore", ROOT / "config/namlab/preflight.json",
                 ROOT / "tools/namlab/README.md"]
        paths += list((ROOT / "docs/experiments/namlab").rglob("*.md"))
        paths += list((ROOT / "docs/experiments/namlab").rglob("*.json"))
        for path in paths:
            with self.subTest(path=str(path)):
                self.assertNotIn(chr(65533), path.read_text(encoding="utf-8"))
        cfg = json.loads((ROOT / "config/namlab/preflight.json").read_text(encoding="utf-8"))
        self.assertIn("\u5927\u4e09\u4e0a", cfg["local"]["experiment_directory"])


if __name__ == "__main__":
    unittest.main()
