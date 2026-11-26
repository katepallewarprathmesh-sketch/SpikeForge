"""Deterministic symmetric signed INT8 weight quantization."""

from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class QuantizationParams:
    scale: float
    zero_point: int = 0
    qmin: int = -127
    qmax: int = 127
    scheme: str = "symmetric_per_tensor"

    def __post_init__(self):
        from numbers import Integral, Real

        if (
            isinstance(self.scale, bool)
            or not isinstance(self.scale, Real)
            or not math.isfinite(float(self.scale))
            or self.scale <= 0
        ):
            raise ValueError("Quantization scale must be finite and positive")
        if (
            isinstance(self.zero_point, bool)
            or not isinstance(self.zero_point, Integral)
            or self.zero_point != 0
        ):
            raise ValueError("Symmetric quantization requires integer zero_point=0")
        if any(isinstance(v, bool) or not isinstance(v, Integral) for v in (self.qmin, self.qmax)):
            raise ValueError("Quantization bounds must be integers")
        if self.qmin < -127 or self.qmax > 127 or self.qmin >= self.qmax:
            raise ValueError("Symmetric INT8 bounds must satisfy -127 <= qmin < qmax <= 127")
        if self.scheme != "symmetric_per_tensor":
            raise ValueError("Only symmetric_per_tensor quantization is supported")


def _to_nested(value: Any):
    if hasattr(value, "detach"):
        value = value.detach().cpu().tolist()
    elif hasattr(value, "tolist"):
        value = value.tolist()
    return value


def _flatten(x):
    if isinstance(x, (list, tuple)):
        for v in x:
            yield from _flatten(v)
    else:
        if isinstance(x, bool):
            raise TypeError("Boolean values are not valid weights")
        try:
            value = float(x)
        except (TypeError, ValueError) as exc:
            raise TypeError(f"Weights must be numeric, got {type(x).__name__}") from exc
        if not math.isfinite(value):
            raise ValueError("Weights must contain only finite values")
        yield value


def _map(x, fn):
    if isinstance(x, (list, tuple)):
        return [_map(v, fn) for v in x]
    if isinstance(x, bool):
        raise TypeError("Boolean values are not valid tensor values")
    value = float(x)
    if not math.isfinite(value):
        raise ValueError("Weights must contain only finite values")
    return fn(value)


def quantize_values(values: Any, *, params: QuantizationParams | None = None):
    """Quantize nested numeric values; Python's deterministic ties-to-even rounding is used."""
    data = _to_nested(values)
    from ..ir.nodes import infer_shape

    infer_shape(data)  # Reject ragged tensors before computing scale or mapping values.
    vals = list(_flatten(data))
    if params is None:
        max_abs = max((abs(v) for v in vals), default=0.0)
        params = QuantizationParams(scale=max_abs / 127.0 if max_abs else 1.0)
    if not isinstance(params, QuantizationParams):
        raise TypeError("params must be QuantizationParams")
    q = _map(data, lambda v: max(params.qmin, min(params.qmax, int(round(v / params.scale)))))
    return q, params


def dequantize_values(values: Any, params: QuantizationParams):
    if not isinstance(params, QuantizationParams):
        raise TypeError("params must be QuantizationParams")
    data = _to_nested(values)
    from numbers import Integral

    from ..ir.nodes import infer_shape

    infer_shape(data)

    def decode(q):
        if isinstance(q, bool) or not isinstance(q, Integral):
            raise TypeError("Quantized values must be integers")
        if not params.qmin <= q <= params.qmax:
            raise ValueError(f"Quantized value {q} is outside [{params.qmin}, {params.qmax}]")
        return (int(q) - params.zero_point) * params.scale

    def visit(value):
        if isinstance(value, (list, tuple)):
            return [visit(item) for item in value]
        return decode(value)

    return visit(data)


def error_metrics(original: Any, reconstructed: Any) -> dict[str, float]:
    from ..ir.nodes import infer_shape

    original_data = _to_nested(original)
    reconstructed_data = _to_nested(reconstructed)
    if infer_shape(original_data) != infer_shape(reconstructed_data):
        raise ValueError("Original and reconstructed tensors must have the same shape")
    a = list(_flatten(original_data))
    b = list(_flatten(reconstructed_data))
    if len(a) != len(b):
        raise ValueError("Original and reconstructed tensors must have the same number of elements")
    if not a:
        return {"mse": 0.0, "mae": 0.0, "max_abs_error": 0.0, "rmse": 0.0}
    errs = [x - y for x, y in zip(a, b)]
    mse = sum(e * e for e in errs) / len(errs)
    return {
        "mse": mse,
        "mae": sum(abs(e) for e in errs) / len(errs),
        "max_abs_error": max(abs(e) for e in errs),
        "rmse": math.sqrt(mse),
    }


def quantize_network(network):
    """Return an independent quantized copy; neuron dynamics remain FP32."""
    from ..ir.validation import assert_valid_network

    assert_valid_network(network)
    result = deepcopy(network)

    def convert(tensor):
        if tensor is None:
            return
        if tensor.metadata.get("role", "parameter") not in {
            "weight",
            "parameter",
            "connection_weight",
        }:
            return
        q, p = quantize_values(tensor.values)
        recon = dequantize_values(q, p)
        tensor.metadata["quantization"] = {
            "scheme": p.scheme,
            "scale": p.scale,
            "zero_point": p.zero_point,
            "qmin": p.qmin,
            "qmax": p.qmax,
            "error": error_metrics(tensor.values, recon),
        }
        tensor.values = q
        tensor.dtype = "int8"

    converted = set()
    for connection in result.connections:
        if connection.weight is not None and id(connection.weight) not in converted:
            convert(connection.weight)
            converted.add(id(connection.weight))
    for tensor in result.tensors.values():
        if id(tensor) not in converted:
            convert(tensor)
            converted.add(id(tensor))
    result.metadata["weight_precision_bits"] = 8
    result.metadata["quantization"] = "symmetric_per_tensor_int8"
    assert_valid_network(result)
    return result
