"""Transformation protocol and safe baseline optimizer hooks."""

from __future__ import annotations

from typing import Protocol

from ..ir.network import Network
from ..ir.validation import assert_valid_network


class Transformation(Protocol):
    name: str

    def apply(self, network: Network) -> Network: ...


def run_pipeline(network: Network, transformations=()) -> Network:
    current = network
    assert_valid_network(current)
    for transform in transformations:
        current = transform.apply(current)
        assert_valid_network(current)
    return current
