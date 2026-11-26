import pytest

from spikeforge import (
    Connection,
    HardwareProfile,
    Network,
    NeuronModel,
    Population,
    Tensor,
    compile_model,
    dequantize_values,
    dumps,
    error_metrics,
    loads,
    quantize_values,
    validate_network,
)
from spikeforge._core.graph.extractor import GraphExtractionError


class Linear:
    def __init__(self, i, o):
        self.in_features = i
        self.out_features = o
        self.weight = [[0.1] * i for _ in range(o)]
        self.bias = [0.0] * o


class LIFNode:
    tau = 2.0
    v_threshold = 1.0


class Sequential:
    def __init__(self, *layers):
        self.layers = layers

    def children(self):
        return iter(self.layers)


def test_end_to_end_int8():
    model = Sequential(Linear(3, 4), LIFNode(), Linear(4, 2), LIFNode())
    result = compile_model(model, precision="int8")
    assert result.network.neuron_count == 6
    assert result.network.synapse_count == 20
    assert all(c.weight.dtype == "int8" for c in result.network.connections)
    assert result.analyze().status == "compatible"
    assert "6 neurons" in result.analyze().summary()


def test_quantization_and_error():
    quantized, params = quantize_values([-1.0, 0.0, 1.0])
    assert quantized == [-127, 0, 127]
    assert params.zero_point == 0
    assert error_metrics([-1, 0, 1], dequantize_values(quantized, params))["max_abs_error"] == 0


def test_round_trip():
    n = Network(
        "tiny",
        [Population("a", 2, NeuronModel("Input")), Population("b", 1)],
        [Connection("c", "a", "b", weight=Tensor("w", [[1, 2]]))],
    )
    restored = loads(dumps(n))
    assert restored.neuron_count == 1 and restored.synapse_count == 2


def test_limits_are_reported():
    model = Sequential(Linear(3, 4), LIFNode())
    profile = HardwareProfile(name="tiny", max_neurons=2, max_synapses=1, supported_neurons=["LIF"])
    report = compile_model(model, target=profile).analyze()
    assert report.status == "incompatible"
    assert {x["code"] for x in report.issues} >= {"max_neurons", "max_synapses"}


def test_plain_ann_rejected():
    with pytest.raises(GraphExtractionError, match="No supported LIF"):
        compile_model(Sequential(Linear(3, 4)))


def test_invalid_connection_rejected():
    n = Network(populations=[Population("p", 1)], connections=[Connection("c", "missing", "p")])
    assert any("unknown source" in e for e in validate_network(n))
