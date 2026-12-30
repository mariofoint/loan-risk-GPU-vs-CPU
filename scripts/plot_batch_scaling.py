"""Benchmark latency per sample from batch size 1 to 10,000 and plot it."""
import argparse
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import pandas as pd

from common import MODELS_DIR, ONNX_MODEL_OPTIMIZED, PROCESSED_DIR

BATCH_SIZES = [1, 10, 100, 1000, 5000, 10000]
BACKENDS = {
    "CPU": "CPUExecutionProvider",
    "GPU": "CUDAExecutionProvider",
    "TensorRT": "TensorrtExecutionProvider",
}

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--repeats", type=int, default=3, help="timed runs per batch size")
parser.add_argument("--warmup", type=int, default=0,
                    help="untimed runs before each batch size (0 includes startup cost)")
args = parser.parse_args()

X = pd.read_csv(PROCESSED_DIR / "X_test.csv").astype("float32").values
sizes = [size for size in BATCH_SIZES if size <= len(X)]


def latency_ms(session, batch):
    """Mean latency per sample, in milliseconds."""
    feed = {session.get_inputs()[0].name: batch}
    for _ in range(args.warmup):
        session.run(None, feed)
    times = []
    for _ in range(args.repeats):
        start = time.perf_counter()
        session.run(None, feed)
        times.append(time.perf_counter() - start)
    return np.mean(times) / len(batch) * 1000


plt.figure(figsize=(10, 6))
for backend, provider in BACKENDS.items():
    if provider not in ort.get_available_providers():
        print(f"{backend}: not available")
        continue
    session = ort.InferenceSession(str(ONNX_MODEL_OPTIMIZED), providers=[provider])
    # ONNX Runtime falls back to CPU if a GPU provider fails to load
    if session.get_providers()[0] != provider:
        print(f"{backend}: failed to load, skipped")
        continue
    results = [latency_ms(session, X[:size]) for size in sizes]
    for size, result in zip(sizes, results):
        print(f"{backend:<9} batch {size:>6,}: {result:.5f} ms/sample")
    plt.plot(sizes, results, marker="o", label=backend)

plt.xscale("log")
plt.yscale("log")
plt.xlabel("Batch Size (log scale)")
plt.ylabel("Latency per Sample (ms, log scale)")
plt.title("Inference Latency vs Batch Size (Log-Log)")
plt.grid(True, which="both", ls="--")
plt.legend()
plt.tight_layout()

plot_path = MODELS_DIR / "batch_scaling_plot.png"
plt.savefig(plot_path)
print(f"Plot saved to {plot_path}")
