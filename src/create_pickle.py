
import pickle
from pathlib import Path
from xgboost import XGBClassifier

from src.rules_engine import (
    HIGH_AMOUNT_THRESHOLD,
    BALANCE_TOLERANCE
)

# Load trained XGBoost model
model = XGBClassifier()
model.load_model("models/xgboost_fraud_model.json")

# Load hybrid decision threshold
with open("models/hybrid_decision_threshold.txt", "r") as file:
    hybrid_threshold = float(file.read().strip())

# Model input features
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

# Bundle model and scoring configuration
risk_bundle = {
    "model": model,
    "features": features,
    "hybrid_model_weight": 0.99,
    "hybrid_rule_weight": 0.01,
    "hybrid_threshold": hybrid_threshold,
    "high_amount_threshold": HIGH_AMOUNT_THRESHOLD,
    "balance_tolerance": BALANCE_TOLERANCE
}

# Create pickle file
output_path = Path("models/transaction_risk_bundle.pkl")

with open(output_path, "wb") as file:
    pickle.dump(risk_bundle, file, protocol=pickle.HIGHEST_PROTOCOL)

print("Pickle file created successfully!")
print(f"Location: {output_path}")
print(f"Model features: {len(features)}")
print(f"Hybrid threshold: {hybrid_threshold}")
