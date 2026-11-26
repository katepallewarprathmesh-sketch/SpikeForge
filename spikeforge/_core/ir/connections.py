from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .nodes import Tensor


@dataclass
class Connection:
    id: str
    source: str
    target: str
    kind: str = "dense"
    weight: Tensor | None = None
    indices: Any = None
    metadata: dict[str, Any] = field(default_factory=dict)
