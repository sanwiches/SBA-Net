"""Narrow process-local compatibility for the recorded PyTorch 1.9 environment."""
import importlib
import inspect


def prepare_tensorboard_import():
    # Old torch.utils.tensorboard dereferences distutils.version without importing it.
    from setuptools import distutils as package
    had_attribute = hasattr(package, "version")
    version = importlib.import_module(package.__name__ + ".version")
    if not hasattr(package, "version"):
        # Also handle a cached submodule after the parent attribute was removed.
        package.version = version
    if not hasattr(package.version, "LooseVersion"):
        raise ImportError("distutils.version.LooseVersion is unavailable")
    return {"version_attribute_present_before": had_attribute,
            "version_module_file": getattr(version, "__file__", None),
            "policy": "import existing submodule only; no package installation or baseline edit"}


def load_cached_state(path, loader):
    # PyTorch 1.9 forwards unknown kwargs to pickle; do not pass weights_only there.
    supports_weights_only = "weights_only" in inspect.signature(loader).parameters
    arguments = {"map_location": "cpu"}
    if supports_weights_only:
        arguments["weights_only"] = True
    state = loader(str(path), **arguments)
    return state, {"weights_only_argument_supported": supports_weights_only,
                   "policy": "weights_only" if supports_weights_only else "legacy_existing_local_cache"}
