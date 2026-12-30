"""Measure sustained latency per sample at one fixed batch size on each backend."""
import argparse
import time

import numpy as np
import onnxruntime as ort
import pandas as pd

from common import ONNX_MODEL_OPTIMIZED, PROCESSED_DIR

BACKENDS = {
    "CPU": ["CPUExecutionProvider"],
    "CUDA": ["CUDAExecutionProvider"],
    "TensorRT": ["TensorrtExecutionProvider", "CUDAExecutionProvider"],
}

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--batch-size", type=int, default=128)
parser.add_argument("--num-batches", type=int, default=100_000, help="batches per trial")
parser.add_argument("--trials", type=int, default=5)
args = parser.parse_args()

X = pd.read_csv(PROCESSED_DIR / "X_test.csv", nrows=args.batch_size).astype("float32").values
batch_size = len(X)


def latency_ms(session):
    """Mean latency per sample, in milliseconds."""
    name = session.get_inputs()[0].name
    trials = []
    for _ in range(args.trials):
        start = time.perf_counter()
        for _ in range(args.num_batches):
            session.run(None, {name: X})
        trials.append((time.perf_counter() - start) / (args.num_batches * batch_size))
    return np.mean(trials) * 1000


print(f"{args.trials} trials of {args.num_batches:,} batches, batch size {batch_size}\n")
available = ort.get_available_providers()
cpu = None
for backend, providers in BACKENDS.items():
    if providers[0] not in available:
        print(f"{backend:<9} not available")
        continue
    session = ort.InferenceSession(str(ONNX_MODEL_OPTIMIZED), providers=providers)
    # ONNX Runtime falls back to CPU if a GPU provider fails to load
    if session.get_providers()[0] != providers[0]:
        print(f"{backend:<9} failed to load, skipped")
        continue
    result = latency_ms(session)
    cpu = cpu or result
    print(f"{backend:<9} {result:.5f} ms/sample ({cpu / result:.2f}x CPU speed)")
