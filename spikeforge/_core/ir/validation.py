"""Structural and shape validation for the SpikeForge IR."""

from __future__ import annotations

import math
from numbers import Integral, Real

from .connections import Connection
from .network import Network, _numel, _sparse_count
from .nodes import NeuronModel, Operation, Population, Tensor, infer_shape


class IRValidationError(ValueError):
    """Raised when an IR violates structural or tensor invariants."""


def _freeze(value):
    if hasattr(value, "tolist") and not isinstance(value, (list, tuple)):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    return value


def _numeric_values(value, *, label, dtype=None):
    errors = []
    if hasattr(value, "tolist") and not isinstance(value, (list, tuple)):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        for item in value:
            errors.extend(_numeric_values(item, label=label, dtype=dtype))
        return errors
    if isinstance(value, bool) or not isinstance(value, Real):
        return [f"{label} contains non-numeric value {value!r}"]
    if not math.isfinite(float(value)):
        return [f"{label} contains non-finite value"]
    if dtype == "int8" and (int(value) != value or not -128 <= value <= 127):
        return [f"{label} contains a value outside int8 range"]
    return []


def _mask_values(value):
    if hasattr(value, "tolist") and not isinstance(value, (list, tuple)):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        return all(_mask_values(item) for item in value)
    return isinstance(value, (bool, Integral, Real)) and value in (0, 1, False, True)


def _valid_sparse_indices(indices, index_format, src_size, dst_size):
    if isinstance(indices, dict):
        if "row" in indices and "col" in indices:
            rows, cols = list(indices["row"]), list(indices["col"])
            if len(rows) != len(cols):
                return ["COO row/col arrays must have equal length"]
            pairs = zip(rows, cols)
        elif "indices" in indices:
            return _valid_sparse_indices(
                indices["indices"], indices.get("format", index_format), src_size, dst_size
            )
        else:
            return ["Sparse index dictionary must contain row/col or indices"]
    else:
        try:
            values = indices.tolist() if hasattr(indices, "tolist") else list(indices)
        except TypeError:
            return ["Sparse indices must be a coordinate array/list"]
        if not values:
            return []
        fmt = index_format.lower()
        if fmt in {"coo_2xn", "coo_rows"} or (
            fmt == "coo"
            and len(values) == 2
            and hasattr(values[0], "__len__")
            and len(values[0]) != 2
        ):
            if len(values) != 2:
                return ["2xN COO indices must have exactly two coordinate rows"]
            if len(values[0]) != len(values[1]):
                return ["COO coordinate rows must have equal length"]
            pairs = zip(values[0], values[1])
        elif fmt in {"coo_nx2", "coo_pairs"} or (
            hasattr(values[0], "__len__") and len(values[0]) == 2
        ):
            if any(not isinstance(p, (list, tuple)) or len(p) != 2 for p in values):
                return ["Nx2 COO indices must contain coordinate pairs"]
            pairs = ((p[0], p[1]) for p in values)
        else:
            return [
                "Sparse indices must use COO format; set index_format to disambiguate the layout"
            ]
    errors = []
    for i, (row, col) in enumerate(pairs):
        if (
            not isinstance(row, Integral)
            or isinstance(row, bool)
            or not isinstance(col, Integral)
            or isinstance(col, bool)
        ):
            errors.append(f"Sparse coordinate {i} must contain integers")
            continue
        if row < 0 or row >= dst_size:
            errors.append(f"Sparse row {row} is outside target size {dst_size}")
        if col < 0 or col >= src_size:
            errors.append(f"Sparse column {col} is outside source size {src_size}")
    return errors


def _validate_network(network: Network) -> list[str]:
    errors: list[str] = []
    if not isinstance(network, Network):
        return ["Expected a Network instance"]
    if network.ir_version != "1.0":
        errors.append(f"Unsupported IR version: {network.ir_version}")
    if not isinstance(network.name, str) or not network.name.strip():
        errors.append("Network name must be a non-empty string")
    if not isinstance(network.metadata, dict):
        errors.append("Network metadata must be a dictionary")
    else:
        if "analysis_incomplete" in network.metadata and not isinstance(
            network.metadata["analysis_incomplete"], bool
        ):
            errors.append("Network analysis_incomplete metadata must be a Boolean")
        if "trace" in network.metadata and not isinstance(network.metadata["trace"], dict):
            errors.append("Network trace metadata must be a dictionary")
        elif isinstance(network.metadata.get("trace"), dict):
            trace = network.metadata["trace"]
            if "guard_required" in trace and not isinstance(trace["guard_required"], bool):
                errors.append("Trace guard_required must be a Boolean")
            fingerprint = trace.get("graph_sha256")
            if fingerprint is not None and (
                not isinstance(fingerprint, str)
                or len(fingerprint) != 64
                or any(c not in "0123456789abcdef" for c in fingerprint)
            ):
                errors.append("Trace graph_sha256 must be a lowercase SHA-256 hex digest")
        if "snn" in network.metadata and not isinstance(network.metadata["snn"], bool):
            errors.append("Network snn metadata must be a Boolean")
        bits = network.metadata.get("weight_precision_bits")
        if bits is not None and (
            isinstance(bits, bool) or not isinstance(bits, Integral) or bits not in {4, 8, 16, 32}
        ):
            errors.append("Network weight_precision_bits must be 4, 8, 16, or 32")
        unmodeled = network.metadata.get("unmodeled_weight_operators", [])
        if not isinstance(unmodeled, list) or any(not isinstance(x, str) for x in unmodeled):
            errors.append("Network unmodeled_weight_operators must be a list of strings")
    for field_name in ("populations", "connections", "operations"):
        if not isinstance(getattr(network, field_name), list):
            errors.append(f"Network {field_name} must be a list")
    if not isinstance(network.tensors, dict):
        errors.append("Network tensors must be a dictionary")
    if not network.populations:
        errors.append("Network must contain at least one population")
    if errors:
        return errors
    pop_ids = [p.id for p in network.populations]
    valid_pop_ids = [x for x in pop_ids if isinstance(x, str) and x]
    if len(valid_pop_ids) != len(pop_ids):
        errors.append("Population ids must be non-empty strings")
    if len(set(valid_pop_ids)) != len(valid_pop_ids):
        errors.append("Population ids must be unique")
    pop_map = {p.id: p for p in network.populations if isinstance(p.id, str) and p.id}
    for p in network.populations:
        if not isinstance(p, Population):
            errors.append(f"Expected Population, got {type(p).__name__}")
            continue
        if isinstance(p.size, bool) or not isinstance(p.size, Integral) or p.size <= 0:
            errors.append(f"Population {p.id!r} size must be a positive integer")
        if not isinstance(p.neuron_model, NeuronModel):
            errors.append(f"Population {p.id!r} requires a NeuronModel")
        else:
            if not isinstance(p.neuron_model.name, str) or not p.neuron_model.name.strip():
                errors.append(f"Population {p.id!r} has an empty neuron model")
            if not isinstance(p.neuron_model.parameters, dict):
                errors.append(f"Population {p.id!r} neuron parameters must be a dictionary")
        if not isinstance(p.metadata, dict):
            errors.append(f"Population {p.id!r} metadata must be a dictionary")
        elif "counts_as_neurons" in p.metadata and not isinstance(
            p.metadata["counts_as_neurons"], bool
        ):
            errors.append(f"Population {p.id!r} counts_as_neurons must be a Boolean")
        elif p.metadata.get("bias_parameter_id") is not None and not isinstance(
            p.metadata.get("bias_parameter_id"), str
        ):
            errors.append(f"Population {p.id!r} bias_parameter_id must be a string")
    shared_parameters = {}

    def register_parameter(parameter_id, signature, label):
        if parameter_id is None:
            return
        if not isinstance(parameter_id, str) or not parameter_id:
            errors.append(f"{label} parameter_id must be a non-empty string")
            return
        previous = shared_parameters.get(parameter_id)
        if previous is not None and previous != signature:
            errors.append(
                f"Shared parameter_id {parameter_id!r} has inconsistent values/shapes ({label})"
            )
        else:
            shared_parameters[parameter_id] = signature

    for population in network.populations:
        if not isinstance(population, Population) or not isinstance(population.metadata, dict):
            continue
        bias_id = population.metadata.get("bias_parameter_id")
        bias = population.metadata.get("bias")
        if bias_id is not None and bias is not None:
            try:
                signature = (infer_shape(bias), "bias", _freeze(bias))
                register_parameter(bias_id, signature, f"population {population.id!r} bias")
            except (TypeError, ValueError) as exc:
                errors.append(f"Population {population.id!r} bias is invalid: {exc}")

    conn_ids = [c.id for c in network.connections]
    valid_conn_ids = [x for x in conn_ids if isinstance(x, str) and x]
    if len(valid_conn_ids) != len(conn_ids):
        errors.append("Connection ids must be non-empty strings")
    if len(set(valid_conn_ids)) != len(valid_conn_ids):
        errors.append("Connection ids must be unique")
    for c in network.connections:
        if not isinstance(c, Connection):
            errors.append(f"Expected Connection, got {type(c).__name__}")
            continue
        if not isinstance(c.source, str) or c.source not in pop_map:
            errors.append(f"Connection {c.id!r} has unknown source {c.source!r}")
        if not isinstance(c.target, str) or c.target not in pop_map:
            errors.append(f"Connection {c.id!r} has unknown target {c.target!r}")
        if not isinstance(c.kind, str) or c.kind not in {"dense", "sparse"}:
            errors.append(f"Connection {c.id!r} has unsupported kind {c.kind!r}")
            continue
        if not isinstance(c.metadata, dict):
            errors.append(f"Connection {c.id!r} metadata must be a dictionary")
            continue
        parameter_id = c.metadata.get("parameter_id")
        if parameter_id is not None and (not isinstance(parameter_id, str) or not parameter_id):
            errors.append(f"Connection {c.id!r} parameter_id must be a non-empty string")
        weight_layout = c.metadata.get("weight_layout")
        if weight_layout is not None and (
            not isinstance(weight_layout, str)
            or weight_layout not in {"out_features,in_features", "in_features,out_features"}
        ):
            errors.append(f"Connection {c.id!r} has unsupported weight_layout {weight_layout!r}")
        if c.kind == "dense" and c.indices is not None:
            errors.append(f"Dense connection {c.id!r} must not specify sparse indices")
        if c.metadata.get("mask") is not None and c.weight is None:
            errors.append(f"Connection {c.id!r} mask requires an explicit weight tensor")
        if c.kind == "sparse" and c.metadata.get("mask") is not None:
            errors.append(
                f"Sparse connection {c.id!r} uses explicit coordinates; a dense mask is not applicable"
            )
        src, dst = pop_map.get(c.source), pop_map.get(c.target)
        if c.kind == "sparse":
            index_format = c.metadata.get("index_format", "coo")
            if not isinstance(index_format, str) or index_format not in {
                "coo",
                "coo_2xn",
                "coo_rows",
                "coo_nx2",
                "coo_pairs",
            }:
                errors.append(
                    f"Connection {c.id!r} has unsupported sparse index_format {index_format!r}"
                )
            if c.indices is None:
                errors.append(f"Sparse connection {c.id!r} requires indices")
            elif src and dst and isinstance(index_format, str):
                errors.extend(
                    f"Connection {c.id!r}: {e}"
                    for e in _valid_sparse_indices(c.indices, index_format, src.size, dst.size)
                )
        if c.weight is None and parameter_id is not None:
            topology_shape = (dst.size, src.size) if src and dst else None
            register_parameter(parameter_id, (topology_shape, None, None), f"connection {c.id!r}")
        if c.weight is not None:
            if not isinstance(c.weight, Tensor):
                errors.append(f"Connection {c.id!r} weight must be a Tensor")
                continue
            if not isinstance(c.weight.name, str) or not c.weight.name:
                errors.append(f"Connection {c.id!r} weight requires a name")
            if not isinstance(c.weight.dtype, str) or not c.weight.dtype:
                errors.append(f"Connection {c.id!r} weight dtype must be a non-empty string")
            if not isinstance(c.weight.metadata, dict):
                errors.append(f"Connection {c.id!r} weight metadata must be a dictionary")
            errors.extend(
                f"Connection {c.id!r} {e}"
                for e in _numeric_values(c.weight.values, label="weight", dtype=c.weight.dtype)
            )
            try:
                actual = infer_shape(c.weight.values)
            except (TypeError, ValueError) as exc:
                errors.append(f"Connection {c.id!r} weight values invalid: {exc}")
                continue
            if c.weight.shape is not None and tuple(c.weight.shape) != actual:
                errors.append(
                    f"Connection {c.id!r} declared weight shape {c.weight.shape} does not match values {actual}"
                )
            shape = actual
            register_parameter(
                c.metadata.get("parameter_id"),
                (shape, c.weight.dtype, _freeze(c.weight.values)),
                f"connection {c.id!r}",
            )
            if c.kind == "sparse" and c.indices is not None and isinstance(index_format, str):
                nnz = _sparse_count(c.indices, index_format)
                if _numel(shape) != nnz:
                    errors.append(
                        f"Connection {c.id!r} sparse weight count {_numel(shape)} does not match {nnz} COO coordinates"
                    )
            if c.kind == "dense" and len(shape) != 2:
                errors.append(
                    f"Connection {c.id!r} dense weights must be rank 2, got shape {shape}"
                )
            if c.kind == "dense" and src and dst and len(shape) == 2:
                expected = (dst.size, src.size)
                layout = c.metadata.get("weight_layout")
                if layout == "out_features,in_features":
                    compatible = shape == expected
                elif layout == "in_features,out_features":
                    compatible = shape == (src.size, dst.size)
                else:
                    compatible = shape in {expected, (src.size, dst.size)}
                if not compatible:
                    errors.append(
                        f"Connection {c.id!r} weight shape {shape} is incompatible with {layout or 'dense'} populations {src.size}->{dst.size}; expected {expected}"
                    )
            if c.metadata.get("mask") is not None:
                if not _mask_values(c.metadata["mask"]):
                    errors.append(
                        f"Connection {c.id!r} mask must contain only Boolean or 0/1 values"
                    )
                try:
                    mask_shape = infer_shape(c.metadata["mask"])
                except (TypeError, ValueError) as exc:
                    errors.append(f"Connection {c.id!r} mask invalid: {exc}")
                    continue
                if mask_shape != shape:
                    errors.append(
                        f"Connection {c.id!r} mask shape {mask_shape} does not match weight shape {shape}"
                    )
    op_ids = [o.id for o in network.operations if isinstance(o, Operation)]
    valid_op_ids = [x for x in op_ids if isinstance(x, str) and x]
    if len(valid_op_ids) != len(network.operations):
        errors.append("Operation ids must be non-empty strings")
    if len(set(valid_op_ids)) != len(valid_op_ids):
        errors.append("Operation ids must be unique")
    known = set(valid_op_ids) | set(valid_pop_ids)
    for o in network.operations:
        if not isinstance(o, Operation):
            errors.append(f"Expected Operation, got {type(o).__name__}")
            continue
        if not isinstance(o.kind, str) or not o.kind.strip():
            errors.append(f"Operation {o.id!r} kind must be a non-empty string")
        if not isinstance(o.inputs, list) or not isinstance(o.outputs, list):
            errors.append(f"Operation {o.id!r} inputs/outputs must be lists")
            continue
        if not isinstance(o.attributes, dict):
            errors.append(f"Operation {o.id!r} attributes must be a dictionary")
        for ref in [*o.inputs, *o.outputs]:
            if not isinstance(ref, str):
                errors.append(f"Operation {o.id!r} references must be strings")
            elif ref not in known:
                errors.append(f"Operation {o.id!r} references unknown value {ref!r}")
    for key, tensor in network.tensors.items():
        if not isinstance(key, str) or not key:
            errors.append("Tensor dictionary keys must be non-empty strings")
            continue
        if not isinstance(tensor, Tensor):
            errors.append(f"Tensor {key!r} must be a Tensor instance")
            continue
        if not isinstance(tensor.name, str) or not tensor.name:
            errors.append(f"Tensor {key!r} requires a name")
        if not isinstance(tensor.metadata, dict):
            errors.append(f"Tensor {key!r} metadata must be a dictionary")
        else:
            role = tensor.metadata.get("role", "parameter")
            allowed_roles = {
                "weight",
                "connection_weight",
                "parameter",
                "bias",
                "activation",
                "constant",
            }
            if not isinstance(role, str) or role not in allowed_roles:
                errors.append(f"Tensor {key!r} has unsupported role {role!r}")
            if tensor.metadata.get("parameter_id") is not None and not isinstance(
                tensor.metadata.get("parameter_id"), str
            ):
                errors.append(f"Tensor {key!r} parameter_id must be a string")
        errors.extend(
            f"Tensor {key!r} {e}"
            for e in _numeric_values(tensor.values, label="values", dtype=tensor.dtype)
        )
        try:
            actual = infer_shape(tensor.values)
        except (TypeError, ValueError) as exc:
            errors.append(f"Tensor {key!r} values invalid: {exc}")
            continue
        if tensor.shape is not None and tuple(tensor.shape) != actual:
            errors.append(
                f"Tensor {key!r} declared shape {tensor.shape} does not match values {actual}"
            )
        tensor_parameter_id = (
            tensor.metadata.get("parameter_id") if isinstance(tensor.metadata, dict) else None
        )
        register_parameter(
            tensor_parameter_id,
            (actual, tensor.dtype, _freeze(tensor.values)),
            f"tensor {key!r}",
        )
        if not isinstance(tensor.dtype, str) or not tensor.dtype:
            errors.append(f"Tensor {key!r} dtype must be a non-empty string")
    return errors


def validate_network(network: Network) -> list[str]:
    """Return actionable invariant errors; never leak incidental exceptions on malformed IR."""
    try:
        return _validate_network(network)
    except Exception as exc:
        return [f"IR validation could not safely complete: {type(exc).__name__}: {exc}"]


def assert_valid_network(network: Network) -> None:
    errors = validate_network(network)
    if errors:
        raise IRValidationError("Invalid network IR:\n- " + "\n- ".join(errors))
