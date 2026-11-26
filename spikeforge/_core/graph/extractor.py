"""PyTorch FX graph extraction with a conservative sequential fallback.

FX nodes are preserved as explicit operations, including operators that the
current hardware profile does not implement. This separates *extractability*
from *target compatibility*: unknown operators are kept in the IR and reported
by analysis instead of discarding otherwise useful graph structure.
"""

from __future__ import annotations

import hashlib
import inspect
from math import prod
from typing import Any

from ..ir.connections import Connection
from ..ir.network import Network
from ..ir.nodes import NeuronModel, Operation, Population, Tensor
from .adapters import ExplicitAdapter


class GraphExtractionError(ValueError):
    pass


_NEURONS = {
    "lif": "LIF",
    "lifnode": "LIF",
    "lifcell": "LIF",
    "leakyintegrateandfire": "LIF",
    "leakyintegrateandfirenode": "LIF",
    "alif": "ALIF",
    "alifnode": "ALIF",
    "alifcell": "ALIF",
}
_LINEAR = {"linear", "fullyconnected", "dense"}


def _is_neuron_module(module):
    cls = module.__class__.__name__.lower()
    return cls in _NEURONS or "lifnode" in cls or "alifnode" in cls


def _scalar(value):
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _module_weights(module):
    weight = getattr(module, "weight", None)
    if weight is None:
        return None
    if hasattr(weight, "detach"):
        arr = weight.detach().cpu()
        vals = arr.tolist()
        shape = tuple(int(v) for v in arr.shape)
        dtype = str(getattr(arr, "dtype", "float32")).replace("torch.", "")
    else:
        vals = weight
        shape = None
        dtype = "float32"
    return Tensor("weight", vals, dtype, shape, {"role": "weight"})


def _parameter_tensor(name, value, role):
    arr = value.detach().cpu()
    return Tensor(
        name,
        arr.tolist(),
        str(arr.dtype).replace("torch.", ""),
        tuple(int(x) for x in arr.shape),
        {"role": role, "parameter_id": name},
    )


def _add_dense_connection(network, *, edge_id, source, target, weight, parameter_id, fx_node):
    populations = {population.id: population for population in network.populations}
    source_population = populations.get(source)
    target_population = populations.get(target)
    expected = (
        (
            target_population.size,
            source_population.size,
        )
        if source_population and target_population
        else None
    )
    if expected is None or weight.shape != expected:
        return False
    network.connections.append(
        Connection(
            edge_id,
            source,
            target,
            "dense",
            weight,
            metadata={
                "weight_layout": "out_features,in_features",
                "fx_node": fx_node,
                "parameter_id": parameter_id,
            },
        )
    )
    return True


def _module_params(module):
    names = (
        "tau",
        "tau_mem",
        "tau_syn",
        "threshold",
        "v_threshold",
        "reset_voltage",
        "v_reset",
        "beta",
        "refractory_period",
    )
    return {name: _scalar(getattr(module, name)) for name in names if hasattr(module, name)}


def _node_refs(value):
    try:
        import torch.fx

        if isinstance(value, torch.fx.Node):
            return value.name
    except ImportError:
        pass
    if isinstance(value, (tuple, list)):
        return [_node_refs(x) for x in value]
    if isinstance(value, dict):
        return {str(k): _node_refs(v) for k, v in value.items()}
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _example_signature(value):
    if isinstance(value, dict):
        return {str(key): _example_signature(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_example_signature(item) for item in value]
    shape = getattr(value, "shape", None)
    if shape is not None:
        return {
            "shape": [str(dim) for dim in shape],
            "dtype": str(getattr(value, "dtype", "unknown")),
        }
    return {"type": type(value).__name__}


def _fx_shape(node):
    meta = node.meta.get("tensor_meta")
    shape = getattr(meta, "shape", None)
    if shape is None:
        val = node.meta.get("val")
        shape = getattr(val, "shape", None)
    if shape is None:
        return None
    try:
        return [int(x) if isinstance(x, int) else str(x) for x in shape]
    except Exception:
        return None


def _population_size(shape, module=None, input_size=None):
    if module is not None and isinstance(getattr(module, "out_features", None), int):
        return max(1, int(module.out_features))
    if shape:
        dims = []
        for x in shape[1:] if len(shape) > 1 else shape:
            if isinstance(x, int) and x > 0:
                dims.append(x)
            else:
                return None
        return max(1, prod(dims)) if dims else None
    return input_size


def _resolve_attr(graph_module, target):
    value = graph_module
    for part in str(target).split("."):
        value = getattr(value, part)
    return value


def _functional_linear_weight_shape(node, graph_module):
    if node.op != "call_function" or _fx_kind(node, None) != "dense" or len(node.args) < 2:
        return None
    weight = node.args[1]
    if getattr(weight, "op", None) != "get_attr":
        return None
    try:
        shape = tuple(int(x) for x in _resolve_attr(graph_module, weight.target).shape)
        return shape if len(shape) == 2 else None
    except (AttributeError, TypeError, ValueError):
        return None


def _input_size_hint(node, graph_module):
    """Infer a placeholder's feature width from Linear module/function consumers."""
    for user in node.users:
        if user.op == "call_module":
            module = graph_module.get_submodule(user.target)
            value = getattr(module, "in_features", None)
            if isinstance(value, int) and value > 0:
                return value
        weight_shape = _functional_linear_weight_shape(user, graph_module)
        if weight_shape and weight_shape[1] > 0:
            return weight_shape[1]
    return None


def _fx_kind(node, module):
    if module is not None:
        cls = module.__class__.__name__.lower()
        if _is_neuron_module(module):
            return "alif" if "alif" in cls else "lif"
        if cls in _LINEAR or cls.endswith("linear"):
            return "dense"
        if cls in {"conv1d", "conv2d", "conv3d"}:
            return cls
        return cls
    if node.op == "placeholder":
        return "input"
    if node.op == "output":
        return "output"
    if node.op == "get_attr":
        return "parameter"
    target = node.target
    if node.op == "call_function":
        name = getattr(target, "__name__", str(target).split(".")[-1]).lower()
        if name == "linear":
            return "dense"
        canonical = {
            "add",
            "sub",
            "mul",
            "div",
            "matmul",
            "relu",
            "sigmoid",
            "tanh",
            "softmax",
            "flatten",
            "reshape",
            "view",
            "transpose",
            "permute",
            "cat",
            "stack",
            "mean",
            "sum",
            "exp",
            "log",
            "sqrt",
            "dropout",
            "identity",
            "eq",
            "gt",
            "lt",
        }
        if name in canonical:
            return name
        module_name = getattr(target, "__module__", "")
        return f"{module_name}.{name}".strip(".").lower()
    if node.op == "call_method":
        return str(target).lower()
    return str(target).lower().replace(" ", "_")


def _extract_fx(model: Any, *, example_inputs=None, concrete_args=None) -> Network:
    try:
        from torch.fx import GraphModule, Tracer
    except ImportError as exc:
        raise GraphExtractionError(
            "PyTorch is not installed; install spikeforge[torch] to use FX extraction"
        ) from exc

    class NeuronPreservingTracer(Tracer):
        def is_leaf_module(self, module, module_qualified_name):
            if _is_neuron_module(module):
                return True
            return super().is_leaf_module(module, module_qualified_name)

    try:
        graph = NeuronPreservingTracer().trace(model, concrete_args=concrete_args)
        graph_module = GraphModule(model, graph)
    except Exception as exc:
        detail = (
            "FX could not trace Python data-dependent control flow. Supply concrete_args to specialize scalar branches, "
            "or implement to_spikeforge_ir() / a custom adapter. Tensor-data-dependent control flow must be represented "
            "with explicit torch.cond/loop operators by the model."
        )
        raise GraphExtractionError(f"FX trace failed: {exc}. {detail}") from exc
    shape_error = None
    example_signature = None
    if example_inputs is not None:
        if isinstance(example_inputs, dict):
            signature = inspect.signature(graph_module.forward)
            bound = signature.bind(**example_inputs)
            bound.apply_defaults()
            example_args = []
            for parameter in signature.parameters.values():
                if parameter.name not in bound.arguments:
                    continue
                value = bound.arguments[parameter.name]
                if parameter.kind == inspect.Parameter.VAR_POSITIONAL:
                    example_args.extend(value)
                elif parameter.kind == inspect.Parameter.VAR_KEYWORD:
                    raise ValueError(
                        "FX shape propagation does not support variadic keyword examples"
                    )
                else:
                    example_args.append(value)
            example_args = tuple(example_args)
        elif isinstance(example_inputs, (tuple, list)):
            example_args = tuple(example_inputs)
        else:
            example_args = (example_inputs,)
        if not example_args:
            raise ValueError("example_inputs must contain at least one positional or keyword input")
        example_signature = _example_signature(example_inputs)
        try:
            from torch.fx.passes.shape_prop import ShapeProp

            ShapeProp(graph_module).propagate(*example_args)
        except Exception as exc:
            shape_error = f"Shape propagation failed: {type(exc).__name__}: {exc}"
    net = Network(name=model.__class__.__name__)
    node_to_pop = {}
    node_by_name = {n.name: n for n in graph_module.graph.nodes}
    unknown_shapes = []
    op_coverage = {}
    for node in graph_module.graph.nodes:
        module = graph_module.get_submodule(node.target) if node.op == "call_module" else None
        kind = _fx_kind(node, module)
        op_id = node.name
        refs = _node_refs((node.args, node.kwargs))
        inputs = []

        def collect_refs(value):
            if isinstance(value, str) and value in node_by_name:
                inputs.append(value)
            elif isinstance(value, list):
                for x in value:
                    collect_refs(x)
            elif isinstance(value, dict):
                for x in value.values():
                    collect_refs(x)

        collect_refs(refs)
        shape = _fx_shape(node)
        attrs = {
            "fx_op": node.op,
            "target": str(node.target),
            "shape": shape,
            "args": refs[0],
            "kwargs": refs[1],
        }
        if node.op == "get_attr":
            value = graph_module
            try:
                for part in str(node.target).split("."):
                    value = getattr(value, part)
                if hasattr(value, "detach"):
                    arr = value.detach().cpu()
                    leaf = str(node.target).split(".")[-1]
                    role = (
                        "weight" if leaf == "weight" else ("bias" if leaf == "bias" else "constant")
                    )
                    net.tensors[node.name] = Tensor(
                        node.name,
                        arr.tolist(),
                        str(arr.dtype).replace("torch.", ""),
                        tuple(int(x) for x in arr.shape),
                        {"role": role, "parameter_id": str(node.target)},
                    )
            except Exception:
                # Keep the get_attr operation even if an exotic attribute cannot
                # be materialized into a serializable tensor.
                attrs["unmaterialized_attribute"] = True
        if module is not None:
            attrs["module_type"] = module.__class__.__name__
            attrs["parameters"] = _module_params(module)
            if isinstance(getattr(module, "out_features", None), int):
                attrs["out_features"] = int(module.out_features)
            if isinstance(getattr(module, "in_features", None), int):
                attrs["in_features"] = int(module.in_features)
        if node.op == "output":
            net.operations.append(Operation(op_id, kind, inputs, [], attrs))
            op_coverage[kind] = op_coverage.get(kind, 0) + 1
            continue
        # Every tensor-valued FX node gets a shape-bearing IR population. Intermediate
        # tensor populations are marked separately from actual neuron populations.
        if node.op != "get_attr":
            prior_size = next(
                (
                    net_pop.size
                    for ref in inputs
                    for net_pop in net.populations
                    if net_pop.id == node_to_pop.get(ref)
                ),
                None,
            )
            hint = _input_size_hint(node, graph_module) if node.op == "placeholder" else None
            functional_weight_shape = (
                _functional_linear_weight_shape(node, graph_module)
                if module is None and kind == "dense"
                else None
            )
            if kind in {"lif", "alif", "identity", "dropout"} and prior_size is not None:
                size = prior_size
            elif node.op == "placeholder" and hint is not None:
                size = hint
            elif shape is None and functional_weight_shape is not None:
                size = functional_weight_shape[0]
            else:
                size = _population_size(shape, module, prior_size or hint)
            known_by_contract = (
                isinstance(getattr(module, "out_features", None), int)
                or (node.op == "placeholder" and hint is not None)
                or (shape is None and functional_weight_shape is not None)
                or (kind in {"lif", "alif", "identity", "dropout"} and prior_size is not None)
            )
            if size is None:
                size = 1
                unknown_shapes.append(node.name)
                attrs["shape_estimated"] = True
            elif shape is None and not known_by_contract:
                unknown_shapes.append(node.name)
                attrs["shape_estimated"] = True
            role = (
                "input"
                if node.op == "placeholder"
                else ("neuron" if kind in {"lif", "alif"} else "tensor")
            )
            neuron = (
                NeuronModel("Input")
                if role == "input"
                else (
                    NeuronModel("ALIF" if kind == "alif" else "LIF", _module_params(module))
                    if role == "neuron"
                    else NeuronModel("Tensor")
                )
            )
            pop = Population(
                node.name,
                size,
                neuron,
                {
                    "role": role,
                    "fx_node": node.name,
                    "shape": shape,
                    "counts_as_neurons": role == "neuron",
                },
            )
            if module is not None and kind in {"lif", "alif"}:
                pop.neuron_model = NeuronModel(
                    "ALIF" if kind == "alif" else "LIF", _module_params(module)
                )
            net.populations.append(pop)
            node_to_pop[node.name] = pop.id
        net.operations.append(Operation(op_id, kind, inputs, [node.name], attrs))
        op_coverage[kind] = op_coverage.get(kind, 0) + 1
        # Capture every parameter for called modules. Only Linear weights are
        # lowered into Connection; unsupported parameterized modules remain in
        # Tensor IR and force analysis_incomplete rather than disappearing.
        if module is not None:
            weight = _module_weights(module)
            source = next((node_to_pop[x] for x in inputs if x in node_to_pop), None)
            target = node_to_pop.get(node.name)
            captured = set()
            if weight is not None:
                parameter_id = f"{node.target}.weight"
                lowered = (
                    kind == "dense"
                    and source
                    and target
                    and _add_dense_connection(
                        net,
                        edge_id=f"edge_{node.name}",
                        source=source,
                        target=target,
                        weight=weight,
                        parameter_id=parameter_id,
                        fx_node=node.name,
                    )
                )
                if lowered:
                    captured.add("weight")
                else:
                    weight.name = parameter_id
                    weight.metadata["parameter_id"] = parameter_id
                    net.tensors[weight.name] = weight
                    attrs["weight_tensor"] = weight.name
                    net.metadata.setdefault("unmodeled_weight_operators", []).append(weight.name)
                    if kind == "dense":
                        net.metadata.setdefault("parameter_shape_mismatches", []).append(
                            {
                                "node": node.name,
                                "weight_shape": list(weight.shape or ()),
                                "source": source,
                                "target": target,
                            }
                        )
            bias = getattr(module, "bias", None)
            if bias is not None and target:
                if hasattr(bias, "detach"):
                    bias = bias.detach().cpu().tolist()
                net.populations[-1].metadata["bias"] = bias
                net.populations[-1].metadata["bias_parameter_id"] = f"{node.target}.bias"
                captured.add("bias")
            if callable(getattr(module, "named_parameters", None)):
                for parameter_name, parameter in module.named_parameters(recurse=True):
                    if parameter_name in captured:
                        continue
                    parameter_leaf = parameter_name.rsplit(".", 1)[-1]
                    role = (
                        "weight"
                        if parameter_leaf.startswith("weight")
                        else "bias"
                        if parameter_leaf.startswith("bias")
                        else "parameter"
                    )
                    parameter_key = f"{node.target}.{parameter_name}"
                    net.tensors[parameter_key] = _parameter_tensor(parameter_key, parameter, role)
                    attrs.setdefault("parameter_tensors", []).append(parameter_key)
                    if role == "weight":
                        net.metadata.setdefault("unmodeled_weight_operators", []).append(
                            parameter_key
                        )
        elif kind == "dense" and node.op == "call_function" and len(node.args) >= 2:
            # Functional torch.nn.functional.linear(x, weight, bias) is common in
            # hand-written models; bind its get_attr tensor into the same edge IR.
            weight_node = node.args[1]
            weight = net.tensors.get(weight_node.name) if hasattr(weight_node, "name") else None
            source = next((node_to_pop[x] for x in inputs if x in node_to_pop), None)
            target = node_to_pop.get(node.name)
            if weight is not None:
                weight.metadata["role"] = "connection_weight"
                parameter_id = str(weight_node.target)
                lowered = (
                    source
                    and target
                    and _add_dense_connection(
                        net,
                        edge_id=f"edge_{node.name}",
                        source=source,
                        target=target,
                        weight=weight,
                        parameter_id=parameter_id,
                        fx_node=node.name,
                    )
                )
                if lowered:
                    net.tensors.pop(weight_node.name, None)
                else:
                    net.metadata.setdefault("unmodeled_weight_operators", []).append(parameter_id)
                    net.metadata.setdefault("parameter_shape_mismatches", []).append(
                        {
                            "node": node.name,
                            "weight_shape": list(weight.shape or ()),
                            "source": source,
                            "target": target,
                        }
                    )
            if len(node.args) > 2 and hasattr(node.args[2], "name"):
                bias_tensor = net.tensors.get(node.args[2].name)
                if bias_tensor is not None and target:
                    net.populations[-1].metadata["bias"] = bias_tensor.values
                    net.populations[-1].metadata["bias_parameter_id"] = str(node.args[2].target)
                    net.tensors.pop(node.args[2].name, None)
    # Record specialization/coverage as compiler provenance for auditability.
    net.metadata.update(
        {
            "source_framework": "pytorch",
            "extractor": "torch.fx",
            "snn": any(p.neuron_model.name in {"LIF", "ALIF"} for p in net.populations),
            "operator_coverage": op_coverage,
            "shape_unknown_nodes": unknown_shapes,
        }
    )
    graph_text = str(graph_module.graph)
    trace_meta = {
        "graph_sha256": hashlib.sha256(graph_text.encode("utf-8")).hexdigest(),
        "guard_required": False,
    }
    training_sensitive = {
        "dropout",
        "dropout1d",
        "dropout2d",
        "dropout3d",
        "alpha_dropout",
        "feature_alpha_dropout",
        "rrelu",
        "stochasticdepth",
        "batchnorm1d",
        "batchnorm2d",
        "batchnorm3d",
    }
    training_modes = {
        name: bool(module.training)
        for name, module in graph_module.named_modules()
        if hasattr(module, "training") and module.__class__.__name__.lower() in training_sensitive
    }
    for fx_node in graph_module.graph.nodes:
        if fx_node.op != "call_function":
            continue
        function_name = getattr(fx_node.target, "__name__", "").lower()
        if function_name not in training_sensitive:
            continue
        training = fx_node.kwargs.get("training")
        if training is None and function_name.startswith("dropout") and len(fx_node.args) > 2:
            training = fx_node.args[2]
        if isinstance(training, bool):
            training_modes[f"functional:{fx_node.name}"] = training
    if training_modes:
        trace_meta["training_modes"] = training_modes
        trace_meta["guard_required"] = True
    if concrete_args:
        trace_meta["specialized_arguments"] = {str(k): _scalar(v) for k, v in concrete_args.items()}
        trace_meta["guard_required"] = True
    if example_signature is not None:
        trace_meta["example_inputs"] = example_signature
    trace_meta["operator_coverage"] = op_coverage
    net.metadata["trace"] = trace_meta
    shape_mismatches = net.metadata.get("parameter_shape_mismatches", [])
    if unknown_shapes or shape_error or shape_mismatches:
        net.metadata["analysis_incomplete"] = True
        net.metadata["shape_analysis"] = {
            "unknown_nodes": unknown_shapes,
            "error": shape_error,
            "parameter_shape_mismatches": shape_mismatches,
        }
    from ..ir.validation import assert_valid_network

    assert_valid_network(net)
    return net


def _extract_sequential(model: Any) -> Network:
    modules = list(model.children()) if callable(getattr(model, "children", None)) else None
    if modules is None:
        raise GraphExtractionError(
            "Model must be a PyTorch module, expose children(), or implement to_spikeforge_ir()"
        )
    if len(modules) == 1 and callable(getattr(modules[0], "children", None)):
        nested = list(modules[0].children())
        if nested:
            modules = nested
    if not modules:
        raise GraphExtractionError("Empty model; provide a sequential feed-forward SNN")
    net = Network(name=model.__class__.__name__)
    previous = None
    pending_neuron = NeuronModel()
    saw_neuron = False
    layer_idx = 0
    for module in modules:
        cls = module.__class__.__name__.lower()
        if cls in _NEURONS or any(token in cls for token in ("lifnode", "alifnode")):
            key = "alif" if "alif" in cls else "lif"
            pending_neuron = NeuronModel(_NEURONS[key], _module_params(module))
            saw_neuron = True
            if net.populations:
                net.populations[-1].neuron_model = pending_neuron
            net.operations.append(
                Operation(
                    f"op_{len(net.operations)}",
                    pending_neuron.name.lower(),
                    attributes=dict(pending_neuron.parameters),
                )
            )
            continue
        if cls in _LINEAR or cls.endswith("linear"):
            in_features = getattr(module, "in_features", None)
            out_features = getattr(module, "out_features", None)
            if not isinstance(out_features, int) or out_features <= 0:
                raise GraphExtractionError(
                    f"Cannot determine output size for {module.__class__.__name__}"
                )
            if previous is None:
                if not isinstance(in_features, int) or in_features <= 0:
                    raise GraphExtractionError("First dense layer must expose in_features")
                inp = Population("input", in_features, NeuronModel("Input"), {"role": "input"})
                net.populations.append(inp)
                previous = inp
            pop = Population(
                f"population_{layer_idx}",
                out_features,
                pending_neuron,
                {"source_module": module.__class__.__name__},
            )
            net.populations.append(pop)
            w = _module_weights(module)
            net.connections.append(
                Connection(
                    f"connection_{layer_idx}",
                    previous.id,
                    pop.id,
                    "dense",
                    w,
                    metadata={"weight_layout": "out_features,in_features"},
                )
            )
            bias = getattr(module, "bias", None)
            if bias is not None:
                if hasattr(bias, "detach"):
                    bias = bias.detach().cpu().tolist()
                pop.metadata["bias"] = bias
            net.operations.append(
                Operation(
                    f"op_{len(net.operations)}",
                    "dense",
                    [previous.id],
                    [pop.id],
                    {"in_features": in_features, "out_features": out_features},
                )
            )
            previous = pop
            layer_idx += 1
            pending_neuron = NeuronModel()
            continue
        # The FX route normally preserves these operators. Retain explicit failure
        # in the fallback so no caller mistakes a partial sequential graph for a full one.
        raise GraphExtractionError(
            f"Sequential fallback cannot represent {module.__class__.__name__}; install PyTorch FX support or use an explicit adapter"
        )
    if not layer_idx:
        raise GraphExtractionError("No supported dense layers were found")
    if not saw_neuron:
        raise GraphExtractionError(
            "No supported LIF/ALIF neuron module found; model does not appear to be an SNN"
        )
    net.metadata.update({"source_framework": "pytorch", "extractor": "sequential", "snn": True})
    from ..ir.validation import assert_valid_network

    assert_valid_network(net)
    return net


def extract_model(model: Any, *, adapter=None, example_inputs=None, concrete_args=None) -> Network:
    """Convert a model to IR.

    PyTorch models use FX first, preserving arbitrary traceable module/function
    operators. ``example_inputs`` enables shape propagation; ``concrete_args``
    specializes Python scalar arguments for branch-specific graphs and records
    the required guard in IR metadata. Specialized graphs are not universally
    valid for other argument values. Non-PyTorch models may use ``children()``
    for the legacy sequential path, or expose ``to_spikeforge_ir()``.
    """
    selected = adapter if adapter is not None else ExplicitAdapter()
    if not callable(getattr(selected, "supports", None)) or not callable(
        getattr(selected, "to_network", None)
    ):
        raise TypeError("adapter must provide supports(model) and to_network(model)")
    if selected.supports(model):
        network = selected.to_network(model)
        from ..ir.validation import assert_valid_network

        assert_valid_network(network)
        return network
    # FX is optional and must not prevent use of framework-independent adapters.
    try:
        import torch

        is_torch_module = isinstance(model, torch.nn.Module)
    except ImportError:
        is_torch_module = False
    try:
        return _extract_fx(model, example_inputs=example_inputs, concrete_args=concrete_args)
    except GraphExtractionError as fx_error:
        if is_torch_module or concrete_args is not None or example_inputs is not None:
            # Never attempt a child-list fallback for a real PyTorch module after
            # tracing failed: it could erase branches and appear successful.
            raise fx_error
        # Lightweight non-PyTorch test/dummy sequential models and users without
        # torch keep the legacy path, but only complete sequential chains pass.
        try:
            return _extract_sequential(model)
        except GraphExtractionError as seq_error:
            raise GraphExtractionError(
                f"FX extraction unavailable/failed ({fx_error}); sequential fallback failed ({seq_error})"
            ) from fx_error
