"""Print the class balance of the raw LendingClub dataset."""
import pandas as pd

from common import RAW_CSV

if not RAW_CSV.exists():
    raise SystemExit(f"File not found: {RAW_CSV}\nSee the README for the download link.")

status = pd.read_csv(RAW_CSV, usecols=["loan_status"])["loan_status"]
status = status[status.isin(["Fully Paid", "Charged Off"])]

print(f"Completed loans: {len(status):,}")
print(status.value_counts())
print((status.value_counts(normalize=True) * 100).round(2))
