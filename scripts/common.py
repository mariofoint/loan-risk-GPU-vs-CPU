"""Paths and model definition shared by every script in the pipeline."""
from pathlib import Path

import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
RAW_CSV = ROOT / "data" / "raw" / "accepted_2007_to_2018Q4.csv"
PROCESSED_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"

TORCH_MODEL = MODELS_DIR / "loan_model.pt"
ONNX_MODEL = MODELS_DIR / "loan_model.onnx"
ONNX_MODEL_OPTIMIZED = MODELS_DIR / "loan_model_optimized.onnx"


class LoanRiskModel(nn.Module):
    """Feedforward classifier: input -> 128 -> 64 -> 1 (probability of default)."""

    def __init__(self, input_dim):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 1)
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        return self.sigmoid(self.fc3(x))
