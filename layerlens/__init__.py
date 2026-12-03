"""LayerLens: interpretable thin-film optics for metal / semiconductor stacks."""
from .materials import METALS, constant, drude, metal, semiconductor, silica
from .stack import Layer, Stack
from .tmm import coherent, field_profile

__all__ = ["METALS", "constant", "drude", "metal", "semiconductor", "silica",
           "Layer", "Stack", "coherent", "field_profile"]
__version__ = "2.0.0"
from .stack import Substrate
__all__.append("Substrate")
