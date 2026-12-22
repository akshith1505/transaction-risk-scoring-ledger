
import pandas as pd
import numpy as np

from xgboost import XGBClassifier
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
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

print("Loading model and validation data...")

model = XGBClassifier()
model.load_model("models/xgboost_fraud_model.json")

df = pd.read_csv("processed/model_data/validation.csv")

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

from sklearn.metrics import precision_recall_curve

precision, recall, thresholds = precision_recall_curve(
    y,
    hybrid_scores
)

f1_scores = (
    2 * precision[:-1] * recall[:-1]
    / (precision[:-1] + recall[:-1] + 1e-10)
)

best_index = np.argmax(f1_scores)
best_threshold = thresholds[best_index]

predictions = (
    hybrid_scores >= best_threshold
).astype(int)

tn, fp, fn, tp = confusion_matrix(
    y, predictions, labels=[0, 1]
).ravel()

print("\n========== BEST HYBRID VALIDATION RESULTS ==========")
print("Best threshold:", best_threshold)
print("Precision:", precision_score(y, predictions, zero_division=0))
print("Recall:", recall_score(y, predictions, zero_division=0))
print("F1-score:", f1_score(y, predictions, zero_division=0))
print("False positives:", fp)
print("False negatives:", fn)
print("True positives:", tp)
print("True negatives:", tn)

print("\nHybrid validation evaluation completed.")