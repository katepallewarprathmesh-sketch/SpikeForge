"""Versioned JSON serialization for SpikeForge IR."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

from .connections import Connection
from .network import Network
from .nodes import NeuronModel, Operation, Population, Tensor
from .validation import assert_valid_network


class IRSerializationError(ValueError):
    """Raised for invalid or non-serializable IR payloads."""


def _plain(value: Any) -> Any:
    if hasattr(value, "detach"):
        value = value.detach().cpu()
    if hasattr(value, "tolist"):
        return _plain(value.tolist())
    if isinstance(value, tuple):
        return [_plain(v) for v in value]
    if isinstance(value, list):
        return [_plain(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise IRSerializationError(f"Unsupported value in IR metadata: {type(value).__name__}")


def to_dict(network: Network) -> dict[str, Any]:
    assert_valid_network(network)
    return {
        "ir_version": network.ir_version,
        "name": network.name,
        "populations": [
            {
                "id": p.id,
                "size": int(p.size),
                "neuron_model": {
                    "name": p.neuron_model.name,
                    "parameters": _plain(p.neuron_model.parameters),
                },
                "metadata": _plain(p.metadata),
            }
            for p in network.populations
        ],
        "connections": [
            {
                "id": c.id,
                "source": c.source,
                "target": c.target,
                "kind": c.kind,
                "weight": None
                if c.weight is None
                else {
                    "name": c.weight.name,
                    "values": _plain(c.weight.values),
                    "dtype": c.weight.dtype,
                    "shape": list(c.weight.shape or ()),
                    "metadata": _plain(c.weight.metadata),
                },
                "indices": _plain(c.indices),
                "metadata": _plain(c.metadata),
            }
            for c in network.connections
        ],
        "operations": [
            {
                "id": o.id,
                "kind": o.kind,
                "inputs": _plain(o.inputs),
                "outputs": _plain(o.outputs),
                "attributes": _plain(o.attributes),
            }
            for o in network.operations
        ],
        "tensors": {
            k: {
                "name": v.name,
                "values": _plain(v.values),
                "dtype": v.dtype,
                "shape": list(v.shape or ()),
                "metadata": _plain(v.metadata),
            }
            for k, v in network.tensors.items()
        },
        "metadata": _plain(network.metadata),
    }


def dumps(network: Network, *, indent: int = 2) -> str:
    payload = to_dict(network)
    try:
        return json.dumps(payload, indent=indent, allow_nan=False, ensure_ascii=False)
    except (TypeError, ValueError) as exc:
        if isinstance(exc, IRSerializationError):
            raise
        raise IRSerializationError(f"Could not serialize IR: {exc}") from exc


def dump(network: Network, path: str | os.PathLike) -> None:
    """Atomically write JSON so interrupted writes do not leave corrupt files."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = dumps(network)
    temp_name = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=target.parent, delete=False
        ) as f:
            temp_name = f.name
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp_name, target)
    finally:
        if temp_name and os.path.exists(temp_name):
            os.unlink(temp_name)


def from_dict(data: dict[str, Any]) -> Network:
    if not isinstance(data, dict):
        raise IRSerializationError("IR document root must be a JSON object")
    try:
        pops = [
            Population(
                x["id"],
                x["size"],
                NeuronModel(
                    x.get("neuron_model", {}).get("name", "LIF"),
                    x.get("neuron_model", {}).get("parameters", {}),
                ),
                x.get("metadata", {}),
            )
            for x in data.get("populations", [])
        ]
        conns = []
        for x in data.get("connections", []):
            w = x.get("weight")
            tensor = (
                None
                if w is None
                else Tensor(
                    w["name"],
                    w["values"],
                    w.get("dtype", "float32"),
                    tuple(w.get("shape", ())) or None,
                    w.get("metadata", {}),
                )
            )
            conns.append(
                Connection(
                    x["id"],
                    x["source"],
                    x["target"],
                    x.get("kind", "dense"),
                    tensor,
                    x.get("indices"),
                    x.get("metadata", {}),
                )
            )
        ops = [
            Operation(
                x["id"],
                x["kind"],
                x.get("inputs", []),
                x.get("outputs", []),
                x.get("attributes", {}),
            )
            for x in data.get("operations", [])
        ]
        tensors = {
            k: Tensor(
                v["name"],
                v["values"],
                v.get("dtype", "float32"),
                tuple(v.get("shape", ())) or None,
                v.get("metadata", {}),
            )
            for k, v in data.get("tensors", {}).items()
        }
        n = Network(
            data.get("name", "network"),
            pops,
            conns,
            ops,
            tensors,
            data.get("metadata", {}),
            data.get("ir_version", "1.0"),
        )
    except (KeyError, TypeError, AttributeError, ValueError) as exc:
        raise IRSerializationError(f"Malformed IR document: {exc}") from exc
    assert_valid_network(n)
    return n


def _reject_constant(value):
    raise IRSerializationError(f"Non-standard JSON constant {value!r} is not allowed")


def loads(text: str) -> Network:
    try:
        data = json.loads(text, parse_constant=_reject_constant)
    except (json.JSONDecodeError, TypeError) as exc:
        raise IRSerializationError(f"Invalid IR JSON: {exc}") from exc
    return from_dict(data)


def load(path: str | os.PathLike) -> Network:
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError as exc:
        raise IRSerializationError(f"Could not read IR file {path!r}: {exc}") from exc
    return loads(text)
