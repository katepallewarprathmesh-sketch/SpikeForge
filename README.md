# SpikeForge

SpikeForge is a software-only, compiler-oriented prototype for extracting supported spiking neural networks into a framework-independent intermediate representation (IR), applying symmetric INT8 weight quantisation, and checking resource constraints against configurable generic hardware profiles.

> This is not a hardware simulator and does not claim compatibility with any commercial neuromorphic processor. Estimates are transparent software-level approximations.

## Quick start

Python 3.10+ is required. Core IR, transforms, serialization, CLI, and analysis use the standard library. Run the no-framework example:

```bash
python examples/explicit_ir.py
```

PyTorch FX support is optional (`pip install -e '.[torch]'`). Use your SNN framework's `LIFNode`-like module or write an adapter; SpikeForge deliberately does not invent or silently reinterpret neuron dynamics:

```python
from spikeforge import compile_model

# model must be a torch.nn.Module; its graph must be traceable by torch.fx.
result = compile_model(
    model,
    precision="int8",
    target="generic_neuromorphic",
    example_inputs=(sample_batch,),  # strongly recommended for shape validation
)
print(result.analyze().summary())
```

### Graph extraction and trace contracts

PyTorch models are first traced with `torch.fx`. Traceable branches, shared modules, functional operators, and unknown/custom operators are preserved as graph operations; operators not listed in the chosen hardware profile remain in the IR and become actionable compatibility findings rather than being silently omitted. `example_inputs` enables FX shape propagation. For Python scalar-controlled branches, pass `concrete_args={"flag": True}` to create a branch-specific graph. The report flags that specialization and records a SHA-256 graph fingerprint plus operator-coverage manifest. Treat the recorded specialization/training modes as guards: a specialized graph is not a promise about other argument values.

Tensor-data-dependent Python control flow cannot be exhaustively compiled by ordinary symbolic tracing. Use an explicit `to_spikeforge_ir()` implementation or custom adapter for models with such control flow; full control-flow lowering is not claimed. FX failures remain explicit with a diagnostic, and incomplete shapes/parameter lowering mark the resource analysis incomplete. The analyzer reports unsupported operations rather than implying that FX traceability means deployability.

## Public API

- `compile_model(model, precision="fp32" | "int8", target="generic_neuromorphic" | HardwareProfile, adapter=None, example_inputs=None, concrete_args=None)`
- `result.network`: framework-independent IR
- `result.analyze()`: structured compatibility/resource report
- `report.summary()` / `report.to_dict()`
- `spikeforge.dumps(network)` / `loads(json_text)` and `dump` / `load`
- `quantize_values`, `dequantize_values`, and `error_metrics`

Example custom profile:

```python
from spikeforge import HardwareProfile

profile = HardwareProfile(
    name="demo_profile",
    max_neurons=512,
    max_synapses=60_000,
    weight_precision=8,
    supported_neurons=["LIF"],
    supported_operations=["dense", "lif"],
    memory_limit_bytes=1024 * 1024,
)
```

A compilation target profile is configuration supplied by the user, not a vendor device specification. INT8 quantisation is symmetric signed per-tensor: `q = clip(round(w / scale), -127, 127)`, with `scale=max(abs(w))/127` (scale 1 for all-zero tensors), zero point 0, and FP32 neuron dynamics retained. Quantization metadata includes the scale and error metrics.

## IR and supported behavior

The IR version is `1.0`, with `Network`, `Population`, `NeuronModel`, `Connection`, `Operation`, and `Tensor` entities. It preserves populations, dense/sparse connection descriptors, weights, biases, and model metadata. Serialization is JSON and validates the graph on load/save.

The resource estimator separates active synapse count from stored weight slots (so a dense pruning mask does not falsely imply compressed memory), accounts for shared weights and configurable COO index width, and reports estimated weight/bias/state storage. It does not model compiler/runtime overhead, routing, timing, or device-specific formats. Missing or unlowered connection parameters are explicitly reported as incomplete analysis.

## Command line

Install the package with `pip install -e .`, then:

```bash
spikeforge validate model.json
spikeforge inspect model.json
spikeforge analyze model.json --weight-precision 8 --max-neurons 512 --json
spikeforge analyze model.json --profile examples/demo_profile.json --json
```

The CLI operates on serialized IR. Hardware limits remain user-defined generic constraints.

## Development

```bash
pip install -e '.[test]'
ruff check .
ruff format --check .
pytest
```

See `examples/` and `ROADMAP.md` for runnable examples and planned extensions. `examples/shd_smoke.py` runs a reproducible structural/INT8 smoke test using one sample from the openly licensed Spiking Heidelberg Digits (SHD) test split; install `h5py` via `pip install -e '.[dataset]'`. The observed run and its limitations are documented in `examples/SHD_SMOKE_RESULTS.md`; current reliability work and remaining release blockers are listed in `PRODUCT_READINESS.md`.
