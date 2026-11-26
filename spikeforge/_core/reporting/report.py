from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..hardware.analyzer import CompatibilityReport


@dataclass
class AnalysisReport:
    compatibility: CompatibilityReport
    model_name: str
    precision: str
    ir_version: str
    trace_manifest: dict[str, Any] | None = None

    @property
    def status(self):
        return self.compatibility.status

    @property
    def resources(self):
        return self.compatibility.resources

    @property
    def issues(self):
        return self.compatibility.issues

    @property
    def warnings(self):
        return self.compatibility.warnings

    def to_dict(self) -> dict[str, Any]:
        d = self.compatibility.to_dict()
        d.update(
            {
                "model_name": self.model_name,
                "precision": self.precision,
                "ir_version": self.ir_version,
                "trace_manifest": self.trace_manifest,
            }
        )
        return d

    def summary(self) -> str:
        r = self.resources
        lines = [
            f"SpikeForge analysis — {self.model_name}",
            f"Status: {self.status.replace('_', ' ').title()}",
            f"Target: {self.compatibility.profile} | Weight precision: {self.precision}",
            f"Resources: {r['neurons']} neurons, {r['synapses']} active synapses, {r['stored_weights']} stored weights, ~{r['estimated_memory_bytes']} bytes estimated memory",
        ]
        if self.trace_manifest and self.trace_manifest.get("graph_sha256"):
            lines.append(f"Trace fingerprint: {self.trace_manifest['graph_sha256'][:16]}…")
        if self.trace_manifest and self.trace_manifest.get("guard_required"):
            lines.append(
                "Trace note: this graph requires its recorded specialization/training guards."
            )
        if self.issues:
            lines.append("Issues:")
            lines.extend(f"  - [{x['code']}] {x['message']}" for x in self.issues)
        if self.warnings:
            lines.append("Warnings:")
            lines.extend(f"  - [{x['code']}] {x['message']}" for x in self.warnings)
        lines.append(
            "Estimates are software-level approximations, not claims about a commercial processor."
        )
        return "\n".join(lines)
