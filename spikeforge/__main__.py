"""Command-line tools for inspecting and analyzing serialized SpikeForge IR."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ._core.hardware.analyzer import analyze_network
from ._core.hardware.profiles import HardwareProfile, generic_neuromorphic
from ._core.ir.serializer import load
from ._core.ir.validation import assert_valid_network


def _parser():
    parser = argparse.ArgumentParser(
        prog="spikeforge", description="Validate and analyze SpikeForge IR JSON"
    )
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("validate", "inspect", "analyze"):
        p = sub.add_parser(name)
        p.add_argument("ir", help="Path to SpikeForge IR JSON")
    p = sub.choices["analyze"]
    p.add_argument(
        "--profile",
        default="generic_neuromorphic",
        help="generic_neuromorphic or path to a JSON HardwareProfile",
    )
    p.add_argument("--max-neurons", type=int)
    p.add_argument("--max-synapses", type=int)
    p.add_argument("--memory-limit-bytes", type=int)
    p.add_argument("--weight-precision", type=int, choices=(4, 8, 16, 32))
    p.add_argument("--neuron-state-precision", type=int, choices=(8, 16, 32, 64))
    p.add_argument("--connectivity-index-precision", type=int, choices=(8, 16, 32, 64))
    p.add_argument("--supported-neuron", action="append")
    p.add_argument("--supported-operation", action="append")
    p.add_argument("--json", action="store_true", help="Emit machine-readable report JSON")
    return parser


def main(argv=None):
    args = _parser().parse_args(argv)
    try:
        network = load(args.ir)
        assert_valid_network(network)
        if args.command == "validate":
            print(
                f"Valid IR v{network.ir_version}: {network.name} ({len(network.populations)} populations, {len(network.connections)} connections)"
            )
            return 0
        if args.command == "inspect":
            report = {
                "name": network.name,
                "ir_version": network.ir_version,
                "neurons": network.neuron_count,
                "synapses": network.synapse_count,
                "stored_weights": network.stored_weight_count,
                "populations": [
                    {"id": p.id, "size": p.size, "neuron_model": p.neuron_model.name}
                    for p in network.populations
                ],
                "operation_kinds": dict(
                    sorted(
                        {
                            k: sum(o.kind == k for o in network.operations)
                            for k in {o.kind for o in network.operations}
                        }.items()
                    )
                ),
            }
            print(json.dumps(report, indent=2))
            return 0
        if args.profile == "generic_neuromorphic":
            profile = generic_neuromorphic(
                max_neurons=args.max_neurons,
                max_synapses=args.max_synapses,
                memory_limit_bytes=args.memory_limit_bytes,
                weight_precision=args.weight_precision or 8,
                neuron_state_precision=args.neuron_state_precision or 32,
                connectivity_index_precision=args.connectivity_index_precision or 32,
                supported_neurons=args.supported_neuron or ["LIF"],
                supported_operations=args.supported_operation or ["dense", "lif", "identity"],
            )
        else:
            profile_path = Path(args.profile)
            if not profile_path.is_file():
                raise ValueError(
                    "--profile must be generic_neuromorphic or a JSON HardwareProfile file"
                )
            profile_data = json.loads(profile_path.read_text(encoding="utf-8"))
            for key in (
                "max_neurons",
                "max_synapses",
                "memory_limit_bytes",
                "weight_precision",
                "neuron_state_precision",
                "connectivity_index_precision",
            ):
                override = getattr(args, key)
                if override is not None:
                    profile_data[key] = override
            if args.supported_neuron:
                profile_data["supported_neurons"] = args.supported_neuron
            if args.supported_operation:
                profile_data["supported_operations"] = args.supported_operation
            profile = HardwareProfile(**profile_data)
        result = analyze_network(network, profile)
        if args.json:
            print(json.dumps(result.to_dict(), indent=2))
        else:
            from ._core.reporting.report import AnalysisReport

            precision = (
                f"int{profile.weight_precision}" if profile.weight_precision < 32 else "fp32"
            )
            print(
                AnalysisReport(
                    result,
                    network.name,
                    precision,
                    network.ir_version,
                    network.metadata.get("trace"),
                ).summary()
            )
        return 0 if result.status in {"compatible", "compatible_with_warnings"} else 1
    except Exception as exc:
        print(f"spikeforge: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
