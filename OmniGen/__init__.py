import importlib

# Lazily expose the heavy public classes (PEP 562). This keeps
# ``from OmniGen import OmniGenPipeline`` working while allowing light
# submodules (e.g. ``OmniGen.utils``, ``OmniGen.region_verifier``) to be
# imported without pulling in the full diffusers/transformers stack.
_LAZY = {
    "OmniGen": ".model",
    "OmniGenProcessor": ".processor",
    "OmniGenScheduler": ".scheduler",
    "OmniGenPipeline": ".pipeline",
}

__all__ = list(_LAZY)


def __getattr__(name):
    if name in _LAZY:
        module = importlib.import_module(_LAZY[name], __name__)
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
