"""Regressions for the recorded PyTorch 1.9 / setuptools import boundary."""
import importlib
from pathlib import Path
import sys
import tempfile
import unittest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from namlab.compat import load_cached_state, prepare_tensorboard_import


class LegacyCompatibilityTest(unittest.TestCase):
    def test_reproduce_missing_distutils_version_and_prime_exact_setuptools_parent(self):
        from setuptools import distutils
        version = importlib.import_module(distutils.__name__ + ".version")
        previous = getattr(distutils, "version", None)
        if hasattr(distutils, "version"):
            del distutils.version
        try:
            old_import = "from setuptools import distutils\nLooseVersion = distutils.version.LooseVersion"
            with self.assertRaises(AttributeError):
                exec(old_import, {})
            outcome = prepare_tensorboard_import()
            namespace = {}; exec(old_import, namespace)
            self.assertIs(namespace["LooseVersion"], version.LooseVersion)
            self.assertFalse(outcome["version_attribute_present_before"])
            self.assertIs(distutils.version, version)
        finally:
            if previous is not None:
                distutils.version = previous
            elif hasattr(distutils, "version"):
                del distutils.version

    def test_torch19_signature_does_not_receive_weights_only(self):
        calls = []
        def legacy(path, map_location=None, pickle_module=None, **pickle_load_args):
            calls.append((path, map_location, pickle_load_args))
            if pickle_load_args:
                raise TypeError("Invalid keyword passed to old pickle loader")
            return {"weight": "fixture"}
        state, policy = load_cached_state("existing.pth", legacy)
        self.assertEqual(state, {"weight": "fixture"})
        self.assertEqual(calls, [("existing.pth", "cpu", {})])
        self.assertFalse(policy["weights_only_argument_supported"])

    def test_modern_signature_requests_weights_only(self):
        calls = []
        def modern(path, map_location=None, *, weights_only=False):
            calls.append((map_location, weights_only)); return {}
        _, policy = load_cached_state("existing.pth", modern)
        self.assertEqual(calls, [("cpu", True)])
        self.assertTrue(policy["weights_only_argument_supported"])

    def test_loading_error_is_not_hidden_by_retrying_another_mode(self):
        calls = []
        def broken(path, map_location=None, *, weights_only=False):
            calls.append(weights_only); raise RuntimeError("corrupted file")
        with self.assertRaisesRegex(RuntimeError, "corrupted file"):
            load_cached_state("existing.pth", broken)
        self.assertEqual(calls, [True])

    def test_real_local_tensor_state_load(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp) / "tiny.pth"
            torch.save({"weight": torch.tensor([1., 2.])}, p)
            state, _ = load_cached_state(p, torch.load)
            self.assertTrue(torch.equal(state["weight"], torch.tensor([1., 2.])))



if __name__ == "__main__":
    unittest.main()
