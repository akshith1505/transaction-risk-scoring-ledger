import pandas as pd
import numpy as np

from xgboost import XGBClassifier
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    average_precision_score
)

FEATURES = [
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
    "transaction_frequency",
    "transaction_velocity",
    "amount_deviation",
    "type_CASH_IN",
    "type_CASH_OUT",
    "type_DEBIT",
    "type_PAYMENT",
    "type_TRANSFER"
]

print("Loading model and test data...")

model = XGBClassifier()
model.load_model("models/xgboost_fraud_model.json")

df = pd.read_csv("processed/model_data/test.csv")

X = df[FEATURES].astype(np.float32)
y = df["isFraud"].astype(int)

print("Generating XGBoost probabilities...")
probabilities = model.predict_proba(X)[:, 1]

print("Calculating deterministic rule scores...")

high_amount = df["amount"].to_numpy() > 1319706.66

is_cash_in_or_transfer = (
    (df["type_CASH_IN"].to_numpy() == 1) |
    (df["type_TRANSFER"].to_numpy() == 1)
)

balance_error = np.abs(
    df["oldbalanceDest"].to_numpy()
    + df["amount"].to_numpy()
    - df["newbalanceDest"].to_numpy()
)

balance_mismatch = (
    is_cash_in_or_transfer & (balance_error > 0.01)
)

rule_scores = (
    high_amount.astype(int) * 20
    + balance_mismatch.astype(int) * 30
)

hybrid_scores = (
    0.99 * probabilities * 100
    + 0.01 * rule_scores
)

with open("models/hybrid_decision_threshold.txt") as f:
    threshold = float(f.read().strip())

predictions = (hybrid_scores >= threshold).astype(int)

tn, fp, fn, tp = confusion_matrix(
    y, predictions, labels=[0, 1]
).ravel()

print("\n========== HYBRID TEST RESULTS ==========")
print("Threshold:", threshold)
print("Precision:", precision_score(y, predictions, zero_division=0))
print("Recall:", recall_score(y, predictions, zero_division=0))
print("F1-score:", f1_score(y, predictions, zero_division=0))
print("PR-AUC:", average_precision_score(y, probabilities))
print("False positives:", fp)
print("False negatives:", fn)
print("True positives:", tp)
print("True negatives:", tn)

print("\nHybrid test evaluation completed.")