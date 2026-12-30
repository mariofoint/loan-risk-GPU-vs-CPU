"""Train the loan default classifier and save its weights."""
import pandas as pd
import torch
import torch.nn as nn

from common import MODELS_DIR, PROCESSED_DIR, TORCH_MODEL, LoanRiskModel

EPOCHS = 100
LEARNING_RATE = 0.001

torch.manual_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Training on device: {device}")

X_train = pd.read_csv(PROCESSED_DIR / "X_train.csv").astype("float32").values
y_train = pd.read_csv(PROCESSED_DIR / "y_train.csv").astype("float32").values
inputs = torch.tensor(X_train, device=device)                  # [n_samples, n_features]
targets = torch.tensor(y_train, device=device).view(-1, 1)     # [n_samples, 1]

model = LoanRiskModel(input_dim=inputs.shape[1]).to(device)
loss_fn = nn.BCELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

# Full-batch training: the whole training set goes through in each epoch
model.train()
for epoch in range(EPOCHS):
    loss = loss_fn(model(inputs), targets)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    print(f"Epoch [{epoch + 1}/{EPOCHS}] - Loss: {loss.item():.4f}")

MODELS_DIR.mkdir(parents=True, exist_ok=True)
torch.save(model.state_dict(), TORCH_MODEL)
print(f"Model saved to {TORCH_MODEL}")
