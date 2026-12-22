
from src.risk_engine import TransactionRiskEngine

engine = TransactionRiskEngine()

transaction = {
    "amount": 1500000.0,
    "oldbalanceOrg": 2000000.0,
    "newbalanceOrig": 500000.0,
    "oldbalanceDest": 100000.0,
    "newbalanceDest": 1600000.0,
    "transaction_frequency": 0,
    "transaction_velocity": 0,
    "amount_deviation": 0.5,
    "type_CASH_IN": 0,
    "type_CASH_OUT": 0,
    "type_DEBIT": 0,
    "type_PAYMENT": 0,
    "type_TRANSFER": 1,
    "transaction_type": "TRANSFER"
}

result = engine.score_transaction(transaction)

print("\n========== TRANSACTION RISK RESULT ==========")

for key, value in result.items():
    print(f"{key}: {value}")
