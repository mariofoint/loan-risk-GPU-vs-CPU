"""Export the trained PyTorch model to ONNX with a dynamic batch dimension."""
import torch

from common import ONNX_MODEL, TORCH_MODEL, LoanRiskModel

weights = torch.load(TORCH_MODEL, map_location="cpu")
input_dim = weights["fc1.weight"].shape[1]

model = LoanRiskModel(input_dim)
model.load_state_dict(weights)
model.eval()

torch.onnx.export(
    model,
    torch.randn(1, input_dim),
    str(ONNX_MODEL),
    export_params=True,
    input_names=["input"],
    output_names=["output"],
    opset_version=12,
    dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
)
print(f"Model exported to {ONNX_MODEL}")
