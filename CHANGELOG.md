# Changelog

## 0.2.0

- Added FX graph extraction with scalar-branch guard metadata and trace fingerprints.
- Added SHD sample smoke-test workflow and explicit result/scope documentation.
- Hardened IR validation, sparse COO/mask accounting, quantization bounds, and JSON handling.
- Separated active synapses from physically stored dense weight slots; added shared-parameter deduplication and configurable COO index-memory/range estimates.
- Added JSON CLI (`validate`, `inspect`, `analyze`), lint/test configuration, and CI workflows.

## 0.1.0

- Initial compiler-oriented IR, sequential extractor, INT8 quantization, generic hardware analysis, and reporting API.
