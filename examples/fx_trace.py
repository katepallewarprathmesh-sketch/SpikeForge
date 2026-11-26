"""Optional FX example: residual operation is preserved and target-checked."""

import torch
from torch import nn

from spikeforge import compile_model


class LIFNode(nn.Module):
    def __init__(self):
        super().__init__()
        self.tau = 2.0
        self.v_threshold = 1.0

    def forward(self, x):
        return x  # placeholder dynamics; use a real SNN framework module in practice


class ResidualSNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(4, 4)
        self.lif = LIFNode()
        self.head = nn.Linear(4, 2)

    def forward(self, x, use_residual: bool):
        y = self.lif(self.fc(x))
        if use_residual:
            y = y + x
        return self.head(y)


if __name__ == "__main__":
    result = compile_model(
        ResidualSNN(),
        precision="int8",
        example_inputs=(torch.randn(2, 4), True),
        concrete_args={"use_residual": True},
    )
    print(result.analyze().summary())
    print("Trace manifest:", result.analyze().to_dict()["trace_manifest"])
