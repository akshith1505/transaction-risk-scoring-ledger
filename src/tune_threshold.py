
import pandas as pd
import numpy as np
import xgboost as xgb

from sklearn.metrics import (
    precision_recall_curve,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

print("Loading model...")

model = xgb.XGBClassifier()
model.load_model("models/xgboost_fraud_model.json")

features = [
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

dtype_map = {col: "float32" for col in features}
dtype_map["isFraud"] = "int8"

print("Loading validation data...")

val_df = pd.read_csv(
    "processed/model_data/validation.csv",
    dtype=dtype_map
)

X_val = val_df[features]
y_val = val_df["isFraud"]

print("Generating validation probabilities...")

probabilities = model.predict_proba(X_val)[:, 1]

precision, recall, thresholds = precision_recall_curve(
    y_val, probabilities
)

# Select threshold that maximizes validation F1
f1_values = (
    2 * precision[:-1] * recall[:-1]
    / (precision[:-1] + recall[:-1] + 1e-12)
)

best_index = np.argmax(f1_values)
best_threshold = thresholds[best_index]

predictions = (
    probabilities >= best_threshold
).astype(int)

print("\nBEST VALIDATION THRESHOLD:", best_threshold)
print("Validation precision:", precision_score(y_val, predictions))
print("Validation recall:", recall_score(y_val, predictions))
print("Validation F1:", f1_score(y_val, predictions))

print("\nValidation confusion matrix:")
print(confusion_matrix(y_val, predictions))

print("\nSelected threshold using validation data only.")
