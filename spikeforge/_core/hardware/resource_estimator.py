"""Transparent storage estimates for an IR and target numeric profile."""

from __future__ import annotations

from numbers import Integral

from ..ir.network import Network
from ..ir.nodes import infer_shape


def _numel(shape):
    n = 1
    for dim in shape or ():
        n *= int(dim)
    return n


def estimate_resources(
    network: Network,
    *,
    weight_precision: int = 32,
    neuron_state_precision: int = 32,
    connectivity_index_precision: int = 32,
) -> dict[str, int]:
    """Estimate model storage; excludes routing, runtime, metadata and compiler overhead."""
    from ..ir.validation import assert_valid_network

    assert_valid_network(network)
    precisions = {
        "weight_precision": (weight_precision, (4, 8, 16, 32)),
        "neuron_state_precision": (neuron_state_precision, (8, 16, 32, 64)),
        "connectivity_index_precision": (connectivity_index_precision, (8, 16, 32, 64)),
    }
    for name, (value, choices) in precisions.items():
        if isinstance(value, bool) or not isinstance(value, Integral) or value not in choices:
            raise ValueError(f"{name} must be one of {choices}")
    weight_bytes = (weight_precision + 7) // 8
    state_bytes = (neuron_state_precision + 7) // 8
    index_bytes = (connectivity_index_precision + 7) // 8
    sparse_index_bytes = network.sparse_synapse_count * 2 * index_bytes
    weight_parameter_bytes = network.stored_weight_count * weight_bytes
    standalone_weight_count = 0
    standalone_bias_count = 0
    connected_parameter_ids = {
        connection.metadata["parameter_id"]
        for connection in network.connections
        if connection.metadata.get("parameter_id") is not None
    }
    seen_standalone_parameters = set(connected_parameter_ids)
    population_bias_ids = {
        population.metadata["bias_parameter_id"]
        for population in network.populations
        if population.metadata.get("bias") is not None
        and population.metadata.get("bias_parameter_id") is not None
    }
    seen_standalone_biases = set(population_bias_ids)
    for tensor_key, tensor in network.tensors.items():
        role = tensor.metadata.get("role", "parameter")
        parameter_id = tensor.metadata.get("parameter_id", tensor_key)
        count = _numel(tensor.shape or infer_shape(tensor.values))
        if role in {"weight", "parameter", "connection_weight"}:
            if parameter_id not in seen_standalone_parameters:
                standalone_weight_count += count
                seen_standalone_parameters.add(parameter_id)
        elif role == "bias" and parameter_id not in seen_standalone_biases:
            standalone_bias_count += count
            seen_standalone_biases.add(parameter_id)
    bias_count = 0
    seen_biases = set()
    for population in network.populations:
        bias = population.metadata.get("bias")
        bias_id = population.metadata.get("bias_parameter_id")
        if bias is not None and (bias_id is None or bias_id not in seen_biases):
            if bias_id is not None:
                seen_biases.add(bias_id)
            try:
                bias_count += _numel(infer_shape(bias))
            except (TypeError, ValueError):
                pass
    standalone_weight_bytes = standalone_weight_count * weight_bytes
    bias_bytes = (bias_count + standalone_bias_count) * weight_bytes
    weight_parameter_bytes = network.stored_weight_count * weight_bytes
    neuron_state_bytes = network.neuron_count * state_bytes
    estimated = weight_parameter_bytes + bias_bytes + neuron_state_bytes + sparse_index_bytes
    return {
        "neurons": network.neuron_count,
        "synapses": network.synapse_count,
        "stored_weights": network.stored_weight_count,
        "weight_parameter_bytes": weight_parameter_bytes,
        "sparse_index_bytes": sparse_index_bytes,
        "standalone_parameter_bytes": standalone_weight_bytes,
        "bias_bytes": bias_bytes,
        "neuron_state_bytes": neuron_state_bytes,
        "estimated_memory_bytes": estimated,
    }
