"""A complete no-framework example using the explicit adapter contract."""

from spikeforge import Connection, Network, NeuronModel, Population, Tensor, compile_model


class ExampleSNN:
    def to_spikeforge_ir(self):
        return Network(
            name="two_population_lif",
            populations=[
                Population("input", 3, NeuronModel("Input"), {"role": "input"}),
                Population("lif_0", 2, NeuronModel("LIF", {"tau": 2.0, "threshold": 1.0})),
            ],
            connections=[
                Connection(
                    "dense_0",
                    "input",
                    "lif_0",
                    weight=Tensor("weights", [[0.2, -0.4, 0.7], [0.1, 0.3, -0.2]]),
                )
            ],
            metadata={"source": "example"},
        )


if __name__ == "__main__":
    result = compile_model(ExampleSNN(), precision="int8")
    print(result.analyze().summary())
