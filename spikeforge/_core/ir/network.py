"""Framework-independent SNN intermediate representation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .connections import Connection
from .nodes import Operation, Population, Tensor


@dataclass
class Network:
    """Versioned graph container. Connection weights use source-to-target semantics."""

    name: str = "network"
    populations: list[Population] = field(default_factory=list)
    connections: list[Connection] = field(default_factory=list)
    operations: list[Operation] = field(default_factory=list)
    tensors: dict[str, Tensor] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    ir_version: str = "1.0"

    @property
    def neuron_count(self) -> int:
        # External inputs and FX tensor intermediates are graph values, not on-chip neurons.
        return sum(
            p.size
            for p in self.populations
            if p.metadata.get(
                "counts_as_neurons",
                p.metadata.get("role") not in {"input", "tensor"}
                and p.neuron_model.name.lower() not in {"input", "tensor"},
            )
        )

    @property
    def stored_weight_count(self) -> int:
        """Number of unique serialized scalar weights before precision conversion."""
        total = 0
        seen_parameters = set()
        for c in self.connections:
            parameter_id = c.metadata.get("parameter_id")
            if parameter_id is not None and parameter_id in seen_parameters:
                continue
            if parameter_id is not None:
                seen_parameters.add(parameter_id)
            if c.weight is not None:
                total += _numel(c.weight.shape)
            elif c.kind == "sparse":
                total += _sparse_count(c.indices, c.metadata.get("index_format", "coo"))
            else:
                src = next((p for p in self.populations if p.id == c.source), None)
                dst = next((p for p in self.populations if p.id == c.target), None)
                total += src.size * dst.size if src and dst else 0
        for key, tensor in self.tensors.items():
            if tensor.metadata.get("role", "parameter") not in {
                "weight",
                "parameter",
                "connection_weight",
            }:
                continue
            parameter_id = tensor.metadata.get("parameter_id", key)
            if parameter_id in seen_parameters:
                continue
            seen_parameters.add(parameter_id)
            total += _numel(tensor.shape)
        return total

    @property
    def sparse_synapse_count(self) -> int:
        return sum(
            _sparse_count(c.indices, c.metadata.get("index_format", "coo"))
            for c in self.connections
            if c.kind == "sparse"
        )

    @property
    def synapse_count(self) -> int:
        """Return stored/active edge count using the declared connectivity format.

        Dense weights count all slots unless a Boolean mask is supplied. Sparse
        connections count COO coordinates; malformed indices are rejected by IR
        validation rather than silently under/over-counted.
        """
        total = 0
        for c in self.connections:
            if c.kind == "sparse":
                total += _sparse_count(c.indices, c.metadata.get("index_format", "coo"))
            elif c.weight is not None:
                mask = c.metadata.get("mask")
                total += (
                    sum(1 for x in _flatten(mask) if bool(x))
                    if mask is not None
                    else _numel(c.weight.shape)
                )
            else:
                src = next((p for p in self.populations if p.id == c.source), None)
                dst = next((p for p in self.populations if p.id == c.target), None)
                total += src.size * dst.size if src and dst else 0
        return total


def _numel(shape):
    n = 1
    for d in shape or ():
        n *= int(d)
    return n


def _flatten(value):
    if hasattr(value, "tolist") and not isinstance(value, (list, tuple)):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        for x in value:
            yield from _flatten(x)
    else:
        yield value


def _sparse_count(indices, index_format="coo"):
    if indices is None:
        return 0
    if isinstance(indices, dict):
        if "indices" in indices:
            return _sparse_count(indices["indices"], indices.get("format", index_format))
        if "row" in indices and "col" in indices:
            return len(indices["row"])
    shape = getattr(indices, "shape", None)
    if shape is not None:
        shape = tuple(int(x) for x in shape)
        if len(shape) == 2:
            if index_format in {"coo_2xn", "coo_rows"}:
                return shape[1]
            if index_format in {"coo_nx2", "coo_pairs"}:
                return shape[0]
            # Standard COO is [rank, nnz]. For rank-2 connectivity, Nx2
            # pair-list input is also accepted when clearly distinguishable.
            if shape[0] == 2:
                return shape[1]
            if shape[1] == 2:
                return shape[0]
        return int(shape[-1]) if shape else 0
    try:
        seq = list(indices)
    except TypeError:
        return 0
    if not seq:
        return 0
    if isinstance(seq[0], (list, tuple)):
        if index_format in {"coo_2xn", "coo_rows"}:
            return len(seq[0])
        if index_format in {"coo_nx2", "coo_pairs"}:
            return len(seq)
        if len(seq) == 2 and all(hasattr(row, "__len__") for row in seq):
            # Two coordinate arrays represent canonical 2xN COO.
            if len(seq[0]) != 2 or len(seq[1]) != 2:
                return len(seq[0])
        return len(seq)
    return len(seq)
