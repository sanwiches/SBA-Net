"""Verify the audit preserves dirty original repositories and rejects unsafe outputs."""
from contextlib import redirect_stdout
import importlib.util
import io
from pathlib import Path
import subprocess
import tempfile
import unittest

SOURCE = Path(__file__).resolve().parents[2] / "tools/namlab/audit_server_state.py"
spec = importlib.util.spec_from_file_location("state_audit", SOURCE)
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def run(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args], stderr=subprocess.STDOUT)


class AuditSafetyTest(unittest.TestCase):
    def fixture(self, parent):
        repo = parent / "SBA-Net"
        repo.mkdir()
        run(repo, "init", "-q")
        (repo / "source.py").write_text("initial = 1\n", encoding="utf-8")
        run(repo, "add", "source.py")
        run(repo, "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
            "commit", "-qm", "fixture")
        (repo / "source.py").write_text("staged = 2\n", encoding="utf-8")
        run(repo, "add", "source.py")
        (repo / "source.py").write_text("unstaged = 3\n", encoding="utf-8")
        (repo / "untracked.txt").write_text("preserve me\n", encoding="utf-8")
        return repo

    def test_preserves_dirty_sources_staging_and_git_metadata(self):
        with tempfile.TemporaryDirectory() as temp:
            parent = Path(temp)
            repo = self.fixture(parent)
            before = {str(p.relative_to(repo)): p.read_bytes() for p in repo.rglob("*") if p.is_file()}
            with redirect_stdout(io.StringIO()):
                report, output = audit.collect(parent, repo, parent / "GeleNet", parent / "report")
            after = {str(p.relative_to(repo)): p.read_bytes() for p in repo.rglob("*") if p.is_file()}
            self.assertEqual(before, after)
            self.assertTrue(report["original_git_state_unchanged"])
            self.assertTrue(report["repositories"]["SBA-Net"]["status"]["value"])
            self.assertFalse(report["baseline_source_comparison"]["available"])
            self.assertFalse(report["training_started"])
            self.assertTrue((output / "audit.json").is_file())

    def test_rejects_reports_inside_either_original(self):
        with tempfile.TemporaryDirectory() as temp:
            parent = Path(temp)
            repo = self.fixture(parent)
            gele = parent / "GeleNet"
            gele.mkdir()
            for out in (repo / "report", gele / "report", repo / "child/../report"):
                with self.assertRaises(ValueError):
                    audit.collect(parent, repo, gele, out)
                self.assertFalse(out.exists())

    def test_refuses_existing_report(self):
        with tempfile.TemporaryDirectory() as temp:
            parent = Path(temp)
            out = parent / "report"
            out.mkdir()
            (out / "keep.txt").write_text("keep", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                audit.collect(parent, parent / "SBA-Net", parent / "GeleNet", out)
            self.assertEqual((out / "keep.txt").read_text(), "keep")

    def test_redacts_credentials_in_remote_urls(self):
        value = audit.safe_text("https://alice:secret@github.com/u/r.git?access_token=secret")
        self.assertNotIn("secret", value)
        self.assertIn("github.com/u/r.git", value)


if __name__ == "__main__":
    unittest.main()
