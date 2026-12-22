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

print("Loading trained model...")
model = XGBClassifier()
model.load_model("models/xgboost_fraud_model.json")

print("Loading saved threshold...")
with open("models/decision_threshold.txt", "r") as file:
    threshold = float(file.read().strip())

print("Loading test data...")
test_df = pd.read_csv("processed/model_data/test.csv")

X_test = test_df[FEATURES].astype(np.float32)
y_test = test_df["isFraud"].astype(np.int8)

print("Generating test predictions...")
probabilities = model.predict_proba(X_test)[:, 1]
predictions = (probabilities >= threshold).astype(int)

tn, fp, fn, tp = confusion_matrix(
    y_test, predictions
).ravel()

precision = precision_score(y_test, predictions, zero_division=0)
recall = recall_score(y_test, predictions, zero_division=0)
f1 = f1_score(y_test, predictions, zero_division=0)
fpr = fp / (fp + tn) if (fp + tn) else 0
pr_auc = average_precision_score(y_test, probabilities)

print("\n========== TEST RESULTS ==========")
print("Threshold:", threshold)
print("Precision:", precision)
print("Recall:", recall)
print("F1-score:", f1)
print("False Positive Rate:", fpr)
print("Test PR-AUC:", pr_auc)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

print("\nDetailed counts:")
print("True Negatives:", tn)
print("False Positives:", fp)
print("False Negatives:", fn)
print("True Positives:", tp)

print("\nTest evaluation completed.")