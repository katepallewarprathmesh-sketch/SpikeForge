"""Serializable, user-configurable hardware constraint profiles."""

from __future__ import annotations

from dataclasses import dataclass, field
from numbers import Integral
from typing import Any


@dataclass
class HardwareProfile:
    name: str = "generic_neuromorphic"
    max_neurons: int | None = None
    max_synapses: int | None = None
    weight_precision: int = 8
    supported_neurons: list[str] = field(default_factory=lambda: ["LIF"])
    supported_operations: list[str] = field(default_factory=lambda: ["dense", "lif", "identity"])
    supported_connectivity: list[str] = field(default_factory=lambda: ["dense", "sparse"])
    memory_limit_bytes: int | None = None
    neuron_state_precision: int = 32
    connectivity_index_precision: int = 32
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("profile name must be a non-empty string")
        for key in ("max_neurons", "max_synapses", "memory_limit_bytes"):
            value = getattr(self, key)
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, Integral) or value < 0
            ):
                raise ValueError(f"{key} must be a non-negative integer or None")
        if (
            isinstance(self.weight_precision, bool)
            or not isinstance(self.weight_precision, Integral)
            or self.weight_precision not in (4, 8, 16, 32)
        ):
            raise ValueError("weight_precision must be one of 4, 8, 16, 32")
        if (
            isinstance(self.neuron_state_precision, bool)
            or not isinstance(self.neuron_state_precision, Integral)
            or self.neuron_state_precision not in (8, 16, 32, 64)
        ):
            raise ValueError("neuron_state_precision must be one of 8, 16, 32, 64")
        if (
            isinstance(self.connectivity_index_precision, bool)
            or not isinstance(self.connectivity_index_precision, Integral)
            or self.connectivity_index_precision not in (8, 16, 32, 64)
        ):
            raise ValueError("connectivity_index_precision must be 8, 16, 32, or 64")
        for key in ("supported_neurons", "supported_operations", "supported_connectivity"):
            values = getattr(self, key)
            if not isinstance(values, (list, tuple)) or any(
                not isinstance(x, str) or not x.strip() for x in values
            ):
                raise ValueError(f"{key} must be a list of non-empty strings")
            normalized = [x.lower() for x in values]
            if len(normalized) != len(set(normalized)):
                raise ValueError(f"{key} entries must be unique")
            setattr(self, key, normalized)
        if not isinstance(self.metadata, dict):
            raise ValueError("profile metadata must be a dictionary")

    def to_dict(self):
        return {
            "name": self.name,
            "max_neurons": self.max_neurons,
            "max_synapses": self.max_synapses,
            "weight_precision": self.weight_precision,
            "supported_neurons": list(self.supported_neurons),
            "supported_operations": list(self.supported_operations),
            "supported_connectivity": list(self.supported_connectivity),
            "memory_limit_bytes": self.memory_limit_bytes,
            "neuron_state_precision": self.neuron_state_precision,
            "connectivity_index_precision": self.connectivity_index_precision,
            "metadata": dict(self.metadata),
        }


def generic_neuromorphic(**overrides) -> HardwareProfile:
    """Return a generic profile; values are software configuration, not device specs."""
    return HardwareProfile(**overrides)
