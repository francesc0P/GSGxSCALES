"""GSGxSCALES: Generalized sub-Gaussian Modeling across Scales."""

from importlib.metadata import PackageNotFoundError, version

from .models import GSG, GSGMIX


try:
    __version__ = version("gsgscales")
except PackageNotFoundError:
    __version__ = "0+unknown"

__all__ = [
    "GSG",
    "GSGMIX",
    "__version__",
]
