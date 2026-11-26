from __future__ import annotations

from dataclasses import dataclass, field

from ..ir.network import Network
from .profiles import HardwareProfile
from .resource_estimator import estimate_resources


@dataclass
class CompatibilityReport:
    status: str
    profile: str
    resources: dict[str, int]
    issues: list[dict[str, str]] = field(default_factory=list)
    warnings: list[dict[str, str]] = field(default_factory=list)
    analysis_complete: bool = True

    def to_dict(self):
        return {
            "status": self.status,
            "profile": self.profile,
            "resources": dict(self.resources),
            "issues": list(self.issues),
            "warnings": list(self.warnings),
            "analysis_complete": self.analysis_complete,
        }


def analyze_network(network: Network, profile: HardwareProfile) -> CompatibilityReport:
    from ..ir.validation import assert_valid_network

    if not isinstance(profile, HardwareProfile):
        raise TypeError("profile must be a HardwareProfile")
    assert_valid_network(network)
    resources = estimate_resources(
        network,
        weight_precision=profile.weight_precision,
        neuron_state_precision=profile.neuron_state_precision,
        connectivity_index_precision=profile.connectivity_index_precision,
    )
    standalone_weights = [
        key
        for key, tensor in network.tensors.items()
        if tensor.metadata.get("role", "parameter") in {"weight", "connection_weight", "parameter"}
    ]
    incomplete_weights = list(network.metadata.get("unmodeled_weight_operators", []))
    incomplete_weights.extend(key for key in standalone_weights if key not in incomplete_weights)
    issues = []
    warnings = []
    complete = not bool(network.metadata.get("analysis_incomplete") or incomplete_weights)

    def issue(code, message):
        issues.append({"code": code, "message": message})

    if not complete:
        detail = network.metadata.get("shape_analysis", {})
        unmodeled = incomplete_weights
        reason = f"unknown/estimated shapes: {detail.get('unknown_nodes', [])}"
        if unmodeled:
            reason += f"; parameterized operators without synapse lowering: {unmodeled}"
        warnings.append(
            {
                "code": "incomplete_shape_analysis",
                "message": f"Resource figures may be incomplete ({reason}).",
            }
        )
    trace = network.metadata.get("trace", {})
    if trace.get("guard_required"):
        warnings.append(
            {
                "code": "specialized_trace",
                "message": "This graph is specialized to concrete argument values; enforce the recorded guards before using it for other inputs.",
            }
        )
    if network.metadata.get("snn") is False:
        warnings.append(
            {
                "code": "not_confirmed_snn",
                "message": "The extracted graph contains no recognized LIF/ALIF neuron modules; it was retained as a general graph, not confirmed as an SNN.",
            }
        )
    if profile.max_neurons is not None and resources["neurons"] > profile.max_neurons:
        issue(
            "max_neurons",
            f"Network has {resources['neurons']} neurons; profile limit is {profile.max_neurons}.",
        )
    if profile.max_synapses is not None and resources["synapses"] > profile.max_synapses:
        issue(
            "max_synapses",
            f"Network has {resources['synapses']} synapses; profile limit is {profile.max_synapses}.",
        )
    if (
        profile.memory_limit_bytes is not None
        and resources["estimated_memory_bytes"] > profile.memory_limit_bytes
    ):
        issue(
            "memory_limit",
            f"Estimated memory is {resources['estimated_memory_bytes']} bytes; profile limit is {profile.memory_limit_bytes}.",
        )
    model_precision = network.metadata.get("weight_precision_bits")
    if model_precision is not None and model_precision != profile.weight_precision:
        issue(
            "precision_mismatch",
            f"Model weights use {model_precision}-bit precision, but profile {profile.name} is configured for {profile.weight_precision}-bit weights.",
        )
    supported_neurons = {n.lower() for n in profile.supported_neurons}
    for pop in network.populations:
        if (
            pop.neuron_model.name.lower() not in supported_neurons
            and pop.neuron_model.name.lower() not in {"input", "tensor"}
        ):
            issue(
                "unsupported_neuron",
                f"Population {pop.id!r} uses unsupported neuron model {pop.neuron_model.name!r}.",
            )
    allowed_ops = {x.lower() for x in profile.supported_operations}
    for op in network.operations:
        if op.kind.lower() in {"input", "output", "parameter"}:
            continue
        if op.kind.lower() not in allowed_ops:
            issue(
                "unsupported_operation",
                f"Operation {op.id!r} ({op.kind}) is not supported by profile {profile.name}; it remains preserved in the IR.",
            )
    allowed_conn = {x.lower() for x in profile.supported_connectivity}
    populations = {population.id: population for population in network.populations}
    for conn in network.connections:
        if conn.kind.lower() not in allowed_conn:
            issue(
                "unsupported_connectivity",
                f"Connection {conn.id!r} uses unsupported {conn.kind} connectivity.",
            )
        if conn.kind == "sparse":
            largest_dimension = max(populations[conn.source].size, populations[conn.target].size)
            if largest_dimension > 2**profile.connectivity_index_precision:
                issue(
                    "index_precision_range",
                    f"Connection {conn.id!r} needs to index a population of size {largest_dimension}, beyond the {profile.connectivity_index_precision}-bit COO index range.",
                )
        if conn.weight is None:
            complete = False
            warnings.append(
                {
                    "code": "missing_weights",
                    "message": f"Connection {conn.id!r} has no weight tensor; parameter storage is topology-based.",
                }
            )
    for p in network.populations:
        if p.neuron_model.name.upper() == "ALIF" and "alif" not in supported_neurons:
            # Already captured above; no duplicate.
            pass
    if not complete:
        status = "analysis_incomplete"
    elif issues:
        status = "incompatible"
    elif warnings:
        status = "compatible_with_warnings"
    else:
        status = "compatible"
    return CompatibilityReport(status, profile.name, resources, issues, warnings, complete)
