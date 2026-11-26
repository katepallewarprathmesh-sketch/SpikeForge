# SHD dataset smoke-test result

**Dataset:** Spiking Heidelberg Digits (SHD), official test split, sample index 0. SHD provides audio-derived spike events over 700 input channels and is released under CC BY 4.0; cite Cramer et al., *The Heidelberg Spiking Data Sets for the Systematic Evaluation of Spiking Neural Networks*, IEEE TNNLS (2022), DOI: https://doi.org/10.1109/TNNLS.2020.3044364.

**Reproduce:**

```bash
pip install -e '.[dataset]'
python examples/shd_smoke.py
# Or point at an already downloaded/extracted HDF5 file:
python examples/shd_smoke.py --dataset /path/to/shd_test.h5 --sample 0
```

The script downloads the official test split when `--dataset` is omitted. The compressed test file is about 36 MB. Dataset source and license details: https://zenkelab.org/resources/spiking-heidelberg-datasets-shd/ and https://zenkelab.org/datasets/shd/.

## Run observed in this workspace

- Sample 0: label 10; 11,273 spike events; 546 of 700 channels active.
- Constructed an explicit 700 → 128 → 20 LIF-oriented structural probe; INT8 compilation and generic-profile analysis returned **Compatible**.
- Estimated 148 modeled neurons, 92,160 synapses, and 92,752 bytes total memory.
- Weight storage estimate: 368,640 bytes at FP32 versus 92,160 bytes at INT8 (75% lower for weights in this probe).

## What this validates—and what it does not

This is a real-data **input-structure, IR-preservation, quantization, and resource-analysis smoke test**: it loads the sample's spike times/units, builds a 700-element per-channel event-count activation, verifies that exact activation survives IR lowering, then quantizes/analyzes a compatible network structure. The deterministic probe weights are untrained; no prediction, classification accuracy, scientific benchmark, hardware execution, or runtime speedup is claimed.
