"""Framework-independent intermediate representation."""

from .connections import Connection
from .network import Network
from .nodes import NeuronModel, Operation, Population, Tensor
from .validation import IRValidationError, assert_valid_network, validate_network

__all__ = [
    "Network",
    "Population",
    "NeuronModel",
    "Connection",
    "Operation",
    "Tensor",
    "IRValidationError",
    "validate_network",
    "assert_valid_network",
]
