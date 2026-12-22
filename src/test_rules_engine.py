
from rules_engine import evaluate_rules


# Test 1: High amount transaction
transaction_1 = {
    "amount": 1500000,
    "transaction_type": "TRANSFER",
    "oldbalanceDest": 100000,
    "newbalanceDest": 1600000
}

# Test 2: Destination balance mismatch
transaction_2 = {
    "amount": 500000,
    "transaction_type": "TRANSFER",
    "oldbalanceDest": 100000,
    "newbalanceDest": 200000
}

# Test 3: Normal transaction
transaction_3 = {
    "amount": 50000,
    "transaction_type": "PAYMENT",
    "oldbalanceDest": 100000,
    "newbalanceDest": 150000
}


transactions = [
    transaction_1,
    transaction_2,
    transaction_3
]

for index, transaction in enumerate(transactions, start=1):

    result = evaluate_rules(transaction)

    print(f"\nTransaction {index}")
    print("Rule score:", result["rule_score"])
    print("Triggered rules:", result["triggered_rules"])
