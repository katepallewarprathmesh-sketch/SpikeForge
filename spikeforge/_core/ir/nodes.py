"""Typed entities used by the SpikeForge intermediate representation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class NeuronModel:
    name: str = "LIF"
    parameters: dict[str, Any] = field(default_factory=dict)


@dataclass
class Population:
    id: str
    size: int
    neuron_model: NeuronModel = field(default_factory=NeuronModel)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Operation:
    id: str
    kind: str
    inputs: list[str] = field(default_factory=list)
    outputs: list[str] = field(default_factory=list)
    attributes: dict[str, Any] = field(default_factory=dict)


@dataclass
class Tensor:
    """A named tensor payload; values may be nested lists or array-like objects."""

    name: str
    values: Any
    dtype: str = "float32"
    shape: tuple[int, ...] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.shape is None:
            self.shape = infer_shape(self.values)


def infer_shape(value: Any) -> tuple[int, ...]:
    shape = getattr(value, "shape", None)
    if shape is not None:
        try:
            return tuple(int(x) for x in shape)
        except (TypeError, ValueError):
            pass
    if isinstance(value, (list, tuple)):
        if not value:
            return (0,)
        child = infer_shape(value[0])
        if any(infer_shape(item) != child for item in value):
            raise ValueError("Tensor values must be rectangular")
        return (len(value),) + child
    return ()
