"""Clean the raw LendingClub CSV and write train/test splits to data/processed/."""
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from common import PROCESSED_DIR, RAW_CSV

NUMERIC = ["loan_amnt", "int_rate", "annual_inc", "dti"]
CATEGORICAL = ["term", "purpose"]
TARGET = "loan_status"

df = pd.read_csv(RAW_CSV, usecols=NUMERIC + CATEGORICAL + [TARGET])

# Keep only loans with a known outcome
df[TARGET] = df[TARGET].map({"Fully Paid": 0, "Charged Off": 1})
df = df.dropna()

df = pd.get_dummies(df, columns=CATEGORICAL, drop_first=True)
X = df.drop(columns=TARGET)
y = df[TARGET].astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# Fit the scaler on the training split only, so no test data leaks into training
scaler = StandardScaler().fit(X_train[NUMERIC])
X_train = X_train.assign(**dict(zip(NUMERIC, scaler.transform(X_train[NUMERIC]).T)))
X_test = X_test.assign(**dict(zip(NUMERIC, scaler.transform(X_test[NUMERIC]).T)))

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
X_train.to_csv(PROCESSED_DIR / "X_train.csv", index=False)
X_test.to_csv(PROCESSED_DIR / "X_test.csv", index=False)
y_train.to_csv(PROCESSED_DIR / "y_train.csv", index=False)
y_test.to_csv(PROCESSED_DIR / "y_test.csv", index=False)

print(f"Saved {len(X_train):,} training and {len(X_test):,} test rows to {PROCESSED_DIR}")
