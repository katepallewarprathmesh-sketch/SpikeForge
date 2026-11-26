"""Optional PyTorch FX integration coverage."""

import pytest

from spikeforge import compile_model
from spikeforge._core.graph.extractor import GraphExtractionError

torch = pytest.importorskip("torch")
nn = torch.nn


class LIFNode(nn.Module):
    def __init__(self):
        super().__init__()
        self.tau = 2.0
        self.v_threshold = 1.0

    def forward(self, x):
        return x


class BranchedSNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(4, 3)
        self.lif = LIFNode()
        self.head = nn.Linear(3, 2)

    def forward(self, x):
        left = self.lif(self.fc(x))
        right = self.lif(self.fc(x))
        return self.head(left + right)


def test_fx_preserves_branch_ops_and_builds_manifest():
    model = BranchedSNN()
    result = compile_model(model, precision="int8", example_inputs=torch.randn(2, 4))
    kinds = {op.kind for op in result.network.operations}
    assert "dense" in kinds and "lif" in kinds
    assert any(kind.endswith("add") for kind in kinds)
    assert result.network.metadata["trace"]["graph_sha256"]
    assert result.network.neuron_count == 6
    # The generic profile refuses unsupported addition, but keeps it in the IR.
    assert any(issue["code"] == "unsupported_operation" for issue in result.analyze().issues)


def test_scalar_branch_specialization_is_disclosed():
    class OptionalPath(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(4, 4)
            self.lif = LIFNode()

        def forward(self, x, use_layer: bool):
            if use_layer:
                x = self.fc(x)
            return self.lif(x)

    result = compile_model(OptionalPath(), concrete_args={"use_layer": True})
    assert result.network.metadata["trace"]["guard_required"] is True
    assert "specialized_trace" in {w["code"] for w in result.analyze().warnings}

    class DataDependentPath(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(4, 4)
            self.lif = LIFNode()

        def forward(self, x):
            if x.sum() > 0:
                x = self.fc(x)
            return self.lif(x)

    with pytest.raises(GraphExtractionError, match="data-dependent control flow"):
        compile_model(DataDependentPath())
