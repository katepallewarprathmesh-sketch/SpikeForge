"""Adapter contract and default PyTorch module recognition (PyTorch is optional)."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from ..ir.network import Network


@runtime_checkable
class ModelAdapter(Protocol):
    def supports(self, model: Any) -> bool: ...
    def to_network(self, model: Any) -> Network: ...


class ExplicitAdapter:
    """Adapter for custom models exposing ``to_spikeforge_ir()``.

    The method must return a ``Network``. This deliberately explicit contract
    prevents silently compiling only a partial/dynamic model graph.
    """

    def supports(self, model: Any) -> bool:
        return callable(getattr(model, "to_spikeforge_ir", None))

    def to_network(self, model: Any) -> Network:
        result = model.to_spikeforge_ir()
        if not isinstance(result, Network):
            raise TypeError("to_spikeforge_ir() must return spikeforge.Network")
        return result
