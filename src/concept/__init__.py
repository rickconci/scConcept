from importlib.metadata import version

from .api import scConcept

__all__ = ["ContrastiveModel", "scConcept"]

__version__ = version("scConcept")


def __getattr__(name: str):
    """Lazy import for models to avoid slow lightning import."""
    if name == "ContrastiveModel":
        from .model import ContrastiveModel
        return ContrastiveModel
    # Backward-compat aliases — old code that imported ContrastiveMLPModel or
    # ContrastiveHybridModel will still work; they all resolve to the single
    # ContrastiveModel (encoder_type in config selects the architecture).
    if name in ("ContrastiveMLPModel", "ContrastiveHybridModel"):
        from .model import ContrastiveModel
        return ContrastiveModel
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
