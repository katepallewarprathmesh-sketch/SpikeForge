"""SpikeForge: a software-only SNN compiler and hardware analysis prototype."""

from ._core.hardware.profiles import HardwareProfile
from ._core.ir.connections import Connection
from ._core.ir.network import Network
from ._core.ir.nodes import NeuronModel, Operation, Population, Tensor
from ._core.ir.serializer import IRSerializationError, dump, dumps, load, loads
from ._core.ir.validation import IRValidationError, assert_valid_network, validate_network
from ._core.transforms.quantization import (
    QuantizationParams,
    dequantize_values,
    error_metrics,
    quantize_values,
)
from .api import CompilationResult, compile_model

__all__ = [
    "compile_model",
    "CompilationResult",
    "HardwareProfile",
    "Network",
    "Population",
    "NeuronModel",
    "Connection",
    "Operation",
    "Tensor",
    "validate_network",
    "assert_valid_network",
    "IRValidationError",
    "IRSerializationError",
    "dumps",
    "loads",
    "dump",
    "load",
    "QuantizationParams",
    "quantize_values",
    "dequantize_values",
    "error_metrics",
]
__version__ = "0.2.0"
