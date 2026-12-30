"""Simplify the ONNX graph (constant folding, shape inference)."""
import onnx
from onnxsim import simplify

from common import ONNX_MODEL, ONNX_MODEL_OPTIMIZED

model, ok = simplify(onnx.load(str(ONNX_MODEL)))
if not ok:
    raise SystemExit("ONNX simplification failed")

onnx.save(model, str(ONNX_MODEL_OPTIMIZED))
print(f"Simplified model saved to {ONNX_MODEL_OPTIMIZED}")
