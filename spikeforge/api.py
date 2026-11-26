"""Small stable public entry point."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ._core.graph.extractor import extract_model
from ._core.hardware.analyzer import analyze_network
from ._core.hardware.profiles import HardwareProfile, generic_neuromorphic
from ._core.ir.network import Network
from ._core.ir.validation import assert_valid_network
from ._core.reporting.report import AnalysisReport
from ._core.transforms.quantization import quantize_network


@dataclass
class CompilationResult:
    network: Network
    precision: str
    target: HardwareProfile
    source_model_name: str

    def analyze(self) -> AnalysisReport:
        compat = analyze_network(self.network, self.target)
        return AnalysisReport(
            compat,
            self.source_model_name,
            self.precision,
            self.network.ir_version,
            self.network.metadata.get("trace"),
        )


def compile_model(
    model: Any,
    precision: str = "fp32",
    target: str | HardwareProfile = "generic_neuromorphic",
    *,
    adapter=None,
    example_inputs=None,
    concrete_args=None,
) -> CompilationResult:
    """Extract, validate, transform and analyze a supported SNN model.

    ``precision`` accepts ``fp32`` (no weight conversion) or ``int8``. The
    target may be a HardwareProfile or the generic profile name. PyTorch
    models are traced with FX; provide ``example_inputs`` for shape propagation
    and ``concrete_args`` to produce a guarded specialization of Python scalar
    branches. Unrecognized operators are preserved in IR and reported as target
    compatibility issues rather than dropped.
    """
    if not isinstance(precision, str):
        raise TypeError("precision must be a string: 'fp32' or 'int8'")
    precision = precision.lower()
    if precision not in {"fp32", "int8"}:
        raise ValueError("precision must be 'fp32' or 'int8'")
    if isinstance(target, HardwareProfile):
        profile = target
    elif isinstance(target, str) and target == "generic_neuromorphic":
        profile = generic_neuromorphic(weight_precision=8 if precision == "int8" else 32)
    else:
        raise ValueError(
            f"Unknown target {target!r}; pass a HardwareProfile to use custom constraints"
        )
    network = extract_model(
        model, adapter=adapter, example_inputs=example_inputs, concrete_args=concrete_args
    )
    if precision == "int8":
        network = quantize_network(network)
    else:
        network.metadata["weight_precision_bits"] = 32
    assert_valid_network(network)
    return CompilationResult(network, precision, profile, network.name)
