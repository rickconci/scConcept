from importlib.metadata import version

from .api import scConcept

__all__ = ["ContrastiveModel", "ContrastiveMLPModel", "scConcept"]

__version__ = version("scConcept")


def __getattr__(name: str):
    """Lazy import for models to avoid slow lightning import."""
    if name == "ContrastiveModel":
        from .model import ContrastiveModel
        return ContrastiveModel
    if name == "ContrastiveMLPModel":
        from .model import ContrastiveMLPModel
        return ContrastiveMLPModel
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
