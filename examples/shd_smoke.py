"""Smoke-test SpikeForge using one real sample from the open SHD test split.

No PyTorch or model-accuracy claim is involved: this checks that SHD's 700-channel
spike-event sample can be inspected and that a matching, explicit SNN IR can be
quantized and analyzed. Install the optional dataset dependency with:
    pip install -e '.[dataset]'
Run with an existing HDF5 file or let the script download the official test split:
    python examples/shd_smoke.py --dataset /path/to/shd_test.h5
    python examples/shd_smoke.py
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import os
import random
import tempfile
import urllib.request
from contextlib import contextmanager

SHD_TEST_URL = "https://zenkelab.org/datasets/shd/shd_test.h5.gz"
SHD_TEST_MD5 = "3062a80ec0c5719404d5b02e166543b1"
MAX_COMPRESSED_BYTES = 100 * 1024 * 1024
INPUT_CHANNELS = 700
NUM_CLASSES = 20


@contextmanager
def _hdf5_path(path: str | None):
    """Yield an HDF5 path, downloading/decompressing SHD test data if requested."""
    if path:
        yield path
        return
    compressed = tempfile.NamedTemporaryFile(suffix=".h5.gz", delete=False)
    extracted = tempfile.NamedTemporaryFile(suffix=".h5", delete=False)
    compressed.close()
    extracted.close()
    try:
        print(f"Downloading SHD test split from {SHD_TEST_URL}")
        downloaded = 0
        with (
            urllib.request.urlopen(SHD_TEST_URL, timeout=60) as response,
            open(compressed.name, "wb") as dst,
        ):
            while block := response.read(1024 * 1024):
                downloaded += len(block)
                if downloaded > MAX_COMPRESSED_BYTES:
                    raise RuntimeError(
                        "SHD test download exceeded the configured 100 MiB safety limit"
                    )
                dst.write(block)
        digest = hashlib.md5(usedforsecurity=False)
        with open(compressed.name, "rb") as source:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != SHD_TEST_MD5:
            raise RuntimeError(
                "SHD test download checksum mismatch; refusing to use corrupted data"
            )
        with gzip.open(compressed.name, "rb") as src, open(extracted.name, "wb") as dst:
            while True:
                block = src.read(1024 * 1024)
                if not block:
                    break
                dst.write(block)
        yield extracted.name
    finally:
        for filename in (compressed.name, extracted.name):
            try:
                os.unlink(filename)
            except FileNotFoundError:
                pass


class SHDProbe:
    """Build a deterministic structural test network sized for the SHD input."""

    def __init__(self, sample_metadata, sample_counts):
        self.sample_metadata = sample_metadata
        self.sample_counts = sample_counts

    def to_spikeforge_ir(self):
        from spikeforge import Connection, Network, NeuronModel, Operation, Population, Tensor

        rng = random.Random(42)
        hidden = 128
        w1 = [[rng.uniform(-0.05, 0.05) for _ in range(INPUT_CHANNELS)] for _ in range(hidden)]
        w2 = [[rng.uniform(-0.05, 0.05) for _ in range(hidden)] for _ in range(NUM_CLASSES)]
        return Network(
            name="shd_700_128_20_probe",
            populations=[
                Population(
                    "input",
                    INPUT_CHANNELS,
                    NeuronModel("Input"),
                    {"role": "input", "counts_as_neurons": False, **self.sample_metadata},
                ),
                Population("hidden", hidden, NeuronModel("LIF", {"tau": 2.0, "threshold": 1.0})),
                Population(
                    "classes", NUM_CLASSES, NeuronModel("LIF", {"tau": 2.0, "threshold": 1.0})
                ),
            ],
            connections=[
                Connection(
                    "input_to_hidden",
                    "input",
                    "hidden",
                    weight=Tensor("w1", w1),
                    metadata={"weight_layout": "out_features,in_features"},
                ),
                Connection(
                    "hidden_to_classes",
                    "hidden",
                    "classes",
                    weight=Tensor("w2", w2),
                    metadata={"weight_layout": "out_features,in_features"},
                ),
            ],
            operations=[
                Operation("dense_1", "dense", ["input"], ["hidden"]),
                Operation("lif_1", "lif", ["hidden"], ["hidden"]),
                Operation("dense_2", "dense", ["hidden"], ["classes"]),
                Operation("lif_2", "lif", ["classes"], ["classes"]),
            ],
            tensors={
                "shd_input_sample": Tensor(
                    "shd_input_sample",
                    self.sample_counts,
                    dtype="float32",
                    metadata={
                        "role": "activation",
                        "sample_index": self.sample_metadata["sample_index"],
                    },
                )
            },
            metadata={
                "dataset": "Spiking Heidelberg Digits (SHD)",
                "test_scope": "single-sample structural/quantization smoke test; untrained probe, no accuracy claim",
            },
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", help="Path to extracted shd_test.h5; downloads official test split if omitted"
    )
    parser.add_argument(
        "--sample", type=int, default=0, help="Sample index to inspect (default: 0)"
    )
    args = parser.parse_args()
    try:
        import h5py
    except ImportError as exc:
        raise SystemExit("Missing h5py. Install with: pip install -e '.[dataset]'") from exc
    from spikeforge import compile_model

    with _hdf5_path(args.dataset) as path:
        with h5py.File(path, "r") as data:
            n = len(data["labels"])
            if not 0 <= args.sample < n:
                raise SystemExit(f"sample index must be between 0 and {n - 1}")
            times = data["spikes/times"][args.sample]
            units = data["spikes/units"][args.sample]
            label = int(data["labels"][args.sample])
            if len(times) != len(units):
                raise RuntimeError("SHD sample has mismatched spike-time and channel arrays")
            if len(units) and (int(units.min()) < 0 or int(units.max()) >= INPUT_CHANNELS):
                raise RuntimeError("SHD event channel is outside [0, 699]")
            counts = [0] * INPUT_CHANNELS
            for channel in units:
                counts[int(channel)] += 1
            sample_metadata = {
                "sample_index": args.sample,
                "label": label,
                "spike_events": len(times),
                "active_channels": sum(v > 0 for v in counts),
                "input_feature_count": len(counts),
            }
    if sample_metadata["input_feature_count"] != INPUT_CHANNELS:
        raise RuntimeError("Input feature vector does not match SHD channel count")
    result = compile_model(
        SHDProbe(sample_metadata, counts), precision="int8", target="generic_neuromorphic"
    )
    input_tensor = result.network.tensors["shd_input_sample"]
    if input_tensor.shape != (INPUT_CHANNELS,) or input_tensor.values != counts:
        raise RuntimeError("The real SHD sample did not survive IR lowering unchanged")
    report = result.analyze()
    print("Dataset: SHD test split (CC BY 4.0), sample", args.sample)
    print(
        f"Sample: label={label}, events={sample_metadata['spike_events']}, active_channels={sample_metadata['active_channels']}/700"
    )
    print(report.summary())
    print("SHD input activation retained in IR: shape=(700,), sum=", sum(input_tensor.values))
    print(
        "Weight storage: FP32 baseline would be",
        report.resources["synapses"] * 4,
        "bytes; INT8 estimate is",
        report.resources["weight_parameter_bytes"],
        "bytes",
    )
    print(
        "Scope: structural compiler smoke test only; probe weights are deterministic and untrained, so this is not an accuracy evaluation."
    )


if __name__ == "__main__":
    main()
