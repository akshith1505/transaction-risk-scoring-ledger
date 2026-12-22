
import pandas as pd
import numpy as np

from xgboost import XGBClassifier
from src.hybrid_scoring import calculate_hybrid_score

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


class TransactionRiskEngine:

    def __init__(self):
        self.model = XGBClassifier()
        self.model.load_model("models/xgboost_fraud_model.json")

        with open("models/hybrid_decision_threshold.txt") as f:
            self.threshold = float(f.read().strip())

        print("Transaction Risk Engine loaded successfully.")

    def score_transaction(self, transaction):

        input_data = pd.DataFrame([transaction])
        input_data = input_data[FEATURES].astype(np.float32)

        probability = self.model.predict_proba(input_data)[0, 1]

        result = calculate_hybrid_score(
            probability,
            transaction
        )

        result["decision_threshold"] = self.threshold

        if result["hybrid_score"] >= self.threshold:
            result["decision"] = "FLAG"
            result["risk_level"] = "HIGH"

        elif result["triggered_rules"]:
            result["decision"] = "REVIEW"
            result["risk_level"] = "MEDIUM"

        else:
            result["decision"] = "ALLOW"
            result["risk_level"] = "LOW"

        return result
