"""Report classification metrics for the trained model on the test split."""
import pandas as pd
import torch
from sklearn.metrics import (accuracy_score, confusion_matrix, precision_score,
                             recall_score, roc_auc_score)

from common import PROCESSED_DIR, TORCH_MODEL, LoanRiskModel

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
X_test = pd.read_csv(PROCESSED_DIR / "X_test.csv").astype("float32").values
y_test = pd.read_csv(PROCESSED_DIR / "y_test.csv").values.ravel()

model = LoanRiskModel(input_dim=X_test.shape[1]).to(device)
model.load_state_dict(torch.load(TORCH_MODEL, map_location=device))
model.eval()

with torch.no_grad():
    probabilities = model(torch.tensor(X_test, device=device)).cpu().numpy().ravel()
predictions = (probabilities >= 0.5).astype(int)

# Always guessing the larger class is the bar that accuracy has to beat
baseline = max(y_test.mean(), 1 - y_test.mean())

print(f"Accuracy:  {accuracy_score(y_test, predictions):.4f} (majority-class baseline {baseline:.4f})")
print(f"Precision: {precision_score(y_test, predictions, zero_division=0):.4f}")
print(f"Recall:    {recall_score(y_test, predictions):.4f}")
print(f"ROC AUC:   {roc_auc_score(y_test, probabilities):.4f}")
print("Confusion matrix (rows = actual, columns = predicted):")
print(confusion_matrix(y_test, predictions))
