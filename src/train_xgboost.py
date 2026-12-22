
import pandas as pd
import numpy as np
import xgboost as xgb
import os

print("Loading training and validation datasets...")

feature_columns = [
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

dtype_map = {
    col: "float32" for col in feature_columns
}
dtype_map["isFraud"] = "int8"

train_df = pd.read_csv(
    "processed/model_data/train.csv",
    dtype=dtype_map
)

val_df = pd.read_csv(
    "processed/model_data/validation.csv",
    dtype=dtype_map
)

X_train = train_df[feature_columns]
y_train = train_df["isFraud"]

X_val = val_df[feature_columns]
y_val = val_df["isFraud"]

# Calculate class imbalance weight
negative = (y_train == 0).sum()
positive = (y_train == 1).sum()

scale_weight = negative / positive

print("\nTraining rows:", len(X_train))
print("Fraud cases:", positive)
print("Class weight:", scale_weight)

print("\nStarting XGBoost training...")

model = xgb.XGBClassifier(
    n_estimators=300,
    max_depth=5,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    tree_method="hist",
    device="cpu",
    max_bin=256,
    scale_pos_weight=scale_weight,
    eval_metric="aucpr",
    early_stopping_rounds=30,
    n_jobs=4,
    random_state=42
)

model.fit(
    X_train,
    y_train,
    eval_set=[(X_val, y_val)],
    verbose=25
)

print("\nTraining completed!")

print("Best iteration:", model.best_iteration)
print("Best validation AUPRC:", model.best_score)

os.makedirs("models", exist_ok=True)

model.save_model("models/xgboost_fraud_model.json")

print("\nModel saved to models/xgboost_fraud_model.json")
