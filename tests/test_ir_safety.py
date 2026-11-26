import pytest

from spikeforge import (
    Connection,
    HardwareProfile,
    IRSerializationError,
    IRValidationError,
    Network,
    NeuronModel,
    Operation,
    Population,
    Tensor,
    dump,
    dumps,
    load,
    loads,
    validate_network,
)
from spikeforge._core.hardware.analyzer import analyze_network
from spikeforge._core.hardware.resource_estimator import estimate_resources
from spikeforge._core.transforms.quantization import QuantizationParams, quantize_network


def test_sparse_coo_count_and_bounds():
    good = Network(
        "sparse",
        [Population("src", 2), Population("dst", 2)],
        [Connection("edge", "src", "dst", "sparse", indices=[[0, 0], [1, 1], [1, 0]])],
    )
    assert validate_network(good) == []
    assert good.synapse_count == 3
    sparse_resources = estimate_resources(good, weight_precision=8, connectivity_index_precision=16)
    assert sparse_resources["sparse_index_bytes"] == 12
    assert sparse_resources["estimated_memory_bytes"] == 31
    bad = Network(
        "sparse",
        [Population("src", 2), Population("dst", 2)],
        [Connection("edge", "src", "dst", "sparse", indices=[[2, 0]])],
    )
    assert any("outside target size" in e for e in validate_network(bad))


def test_sparse_weight_count_must_match_indices():
    net = Network(
        "sparse",
        [Population("src", 2), Population("dst", 2)],
        [
            Connection(
                "edge",
                "src",
                "dst",
                "sparse",
                Tensor("w", [0.5]),
                indices=[[0, 0], [1, 1]],
            )
        ],
    )
    assert any("does not match" in e for e in validate_network(net))


def test_sparse_profile_reports_index_width_overflow():
    net = Network(
        "wide-sparse",
        [Population("src", 300), Population("dst", 2)],
        [Connection("edge", "src", "dst", "sparse", indices=[[0, 0]])],
    )
    profile = HardwareProfile(
        name="tiny-index",
        connectivity_index_precision=8,
        supported_connectivity=["sparse"],
    )
    report = analyze_network(net, profile)
    assert any(issue["code"] == "index_precision_range" for issue in report.issues)


def test_dense_mask_counts_active_edges_but_not_compressed_storage():
    net = Network(
        "masked",
        [Population("src", 2), Population("dst", 2)],
        [
            Connection(
                "edge",
                "src",
                "dst",
                weight=Tensor("w", [[1, 2], [3, 4]]),
                metadata={"mask": [[True, False], [0, 1]]},
            )
        ],
    )
    assert validate_network(net) == []
    assert net.synapse_count == 2
    resources = estimate_resources(net, weight_precision=8)
    assert resources["stored_weights"] == 4
    assert resources["weight_parameter_bytes"] == 4


def test_shared_parameters_count_once_for_storage():
    w = Tensor("shared_w", [[1, 2], [3, 4]])
    net = Network(
        "shared",
        [Population("src", 2), Population("a", 2), Population("b", 2)],
        [
            Connection("edge_a", "src", "a", weight=w, metadata={"parameter_id": "layer.weight"}),
            Connection("edge_b", "src", "b", weight=w, metadata={"parameter_id": "layer.weight"}),
        ],
    )
    assert net.synapse_count == 8
    assert net.stored_weight_count == 4
    assert estimate_resources(net, weight_precision=8)["weight_parameter_bytes"] == 4
    quantized = quantize_network(net)
    assert quantized.connections[0].weight is quantized.connections[1].weight
    assert quantized.connections[0].weight.dtype == "int8"


def test_reused_parameter_id_requires_identical_values():
    net = Network(
        "bad-sharing",
        [Population("src", 2), Population("a", 2), Population("b", 2)],
        [
            Connection(
                "one",
                "src",
                "a",
                weight=Tensor("w1", [[1, 2], [3, 4]]),
                metadata={"parameter_id": "shared"},
            ),
            Connection(
                "two",
                "src",
                "b",
                weight=Tensor("w2", [[1, 2], [3, 5]]),
                metadata={"parameter_id": "shared"},
            ),
        ],
    )
    assert any("inconsistent values/shapes" in error for error in validate_network(net))


def test_quantization_rejects_nonfinite_ragged_and_invalid_bounds():
    from spikeforge import dequantize_values, quantize_values

    with pytest.raises(ValueError, match="finite"):
        quantize_values([1.0, float("nan")])
    with pytest.raises(ValueError, match="rectangular"):
        quantize_values([[1.0], [1.0, 2.0]])
    with pytest.raises(ValueError, match="bounds"):
        QuantizationParams(1.0, qmin=-200)
    with pytest.raises(ValueError, match="zero_point"):
        QuantizationParams(1.0, zero_point=2)
    params = QuantizationParams(1.0)
    with pytest.raises(ValueError, match="outside"):
        dequantize_values([128], params)
    with pytest.raises(TypeError, match="integers"):
        dequantize_values([1.5], params)


def test_quantization_is_copy_and_skips_bias_and_activation_tensors():
    net = Network(
        "copy",
        [Population("p", 2)],
        tensors={
            "bias": Tensor("bias", [0.25, 0.5], metadata={"role": "bias"}),
            "activation": Tensor("activation", [0, 2, 1], metadata={"role": "activation"}),
        },
    )
    quantized = quantize_network(net)
    assert quantized is not net
    assert quantized.tensors["bias"].dtype == "float32"
    assert quantized.tensors["activation"].dtype == "float32"
    assert quantized.tensors["activation"].values == [0, 2, 1]
    assert net.metadata.get("weight_precision_bits") is None
    assert quantized.metadata["weight_precision_bits"] == 8


def test_precision_mismatch_and_unmodeled_weights_are_visible():
    net = Network(
        "unmapped",
        [Population("p", 2)],
        tensors={"kernel": Tensor("kernel", [[1, 2], [3, 4]], metadata={"role": "weight"})},
    )
    net.metadata["weight_precision_bits"] = 8
    report = analyze_network(net, HardwareProfile(name="fp32-profile", weight_precision=32))
    assert report.status == "analysis_incomplete"
    codes = {x["code"] for x in report.warnings}
    assert "incomplete_shape_analysis" in codes
    assert any(x["code"] == "precision_mismatch" for x in report.issues)


def test_operation_references_must_resolve():
    net = Network(
        "dangling", [Population("p", 1)], operations=[Operation("op", "dense", ["missing"], ["p"])]
    )
    assert any("unknown value" in e for e in validate_network(net))


def test_empty_network_and_nan_json_are_rejected():
    with pytest.raises(IRValidationError, match="at least one population"):
        dumps(Network())
    with pytest.raises(IRSerializationError, match="Non-standard JSON constant"):
        loads('{"populations":[],"value":NaN}')


def test_malformed_objects_return_validation_errors_not_tracebacks():
    assert validate_network(Network(populations=[object()]))
    assert validate_network(Network(populations=[Population("p", 1)], connections=[object()]))


def test_memory_counts_nested_bias_values():
    net = Network("bias", [Population("p", 2, metadata={"bias": [[1, 2], [3, 4]]})])
    resources = estimate_resources(net, weight_precision=8)
    assert resources["bias_bytes"] == 4
    assert resources["estimated_memory_bytes"] == 12


def test_profile_rejects_bad_types_and_duplicate_capabilities():
    with pytest.raises(ValueError, match="non-negative integer"):
        HardwareProfile(max_neurons=1.5)
    with pytest.raises(ValueError, match="unique"):
        HardwareProfile(supported_operations=["dense", "DENSE"])
    with pytest.raises(ValueError, match="connectivity_index_precision"):
        HardwareProfile(connectivity_index_precision=12)


def test_int8_tensor_values_are_range_checked():
    net = Network("bad-int8", [Population("p", 1)], tensors={"w": Tensor("w", [128], "int8")})
    assert any("int8 range" in error for error in validate_network(net))


def test_atomic_json_round_trip(tmp_path):
    net = Network("roundtrip", [Population("lif", 2, NeuronModel("LIF"))])
    path = tmp_path / "nested" / "net.json"
    dump(net, path)
    assert load(path).name == "roundtrip"
