"""Microbenchmark for the pure-Python quantization path (no device claims)."""

from time import perf_counter

from spikeforge import quantize_values

if __name__ == "__main__":
    values = [[((r * 17 + c * 13) % 201 - 100) / 100 for c in range(256)] for r in range(256)]
    start = perf_counter()
    quantize_values(values)
    elapsed = perf_counter() - start
    print(f"Quantized 65,536 scalar weights in {elapsed:.4f}s (host Python benchmark)")
