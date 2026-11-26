import json

from spikeforge import Connection, Network, NeuronModel, Population, Tensor, dumps
from spikeforge.__main__ import main


def _write_ir(tmp_path):
    model = Network(
        "cli-demo",
        [
            Population("input", 2, NeuronModel("Input"), {"counts_as_neurons": False}),
            Population("lif", 1, NeuronModel("LIF")),
        ],
        [Connection("edge", "input", "lif", weight=Tensor("w", [[0.25, 0.5]]))],
    )
    path = tmp_path / "model.json"
    path.write_text(dumps(model), encoding="utf-8")
    return path


def test_cli_validate_and_inspect(tmp_path, capsys):
    path = _write_ir(tmp_path)
    assert main(["validate", str(path)]) == 0
    assert "Valid IR" in capsys.readouterr().out
    assert main(["inspect", str(path)]) == 0
    info = json.loads(capsys.readouterr().out)
    assert info["synapses"] == 2 and info["neurons"] == 1


def test_cli_analyze_json(tmp_path, capsys):
    path = _write_ir(tmp_path)
    assert main(["analyze", str(path), "--weight-precision", "32", "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "compatible"


def test_cli_custom_profile_file(tmp_path, capsys):
    ir = _write_ir(tmp_path)
    profile = tmp_path / "profile.json"
    profile.write_text(
        json.dumps(
            {
                "name": "small-profile",
                "max_neurons": 0,
                "max_synapses": 10,
                "weight_precision": 32,
                "supported_neurons": ["LIF"],
                "supported_operations": ["dense", "lif"],
            }
        ),
        encoding="utf-8",
    )
    assert main(["analyze", str(ir), "--profile", str(profile), "--json"]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "incompatible"
    assert report["profile"] == "small-profile"
