
from hybrid_scoring import calculate_hybrid_score


# Test 1: High model probability + high transaction amount
transaction_1 = {
    "amount": 1500000,
    "transaction_type": "TRANSFER",
    "oldbalanceDest": 100000,
    "newbalanceDest": 1600000
}

# Test 2: Low model probability + balance mismatch
transaction_2 = {
    "amount": 500000,
    "transaction_type": "TRANSFER",
    "oldbalanceDest": 100000,
    "newbalanceDest": 200000
}

# Test 3: Low model probability + no rule triggers
transaction_3 = {
    "amount": 50000,
    "transaction_type": "PAYMENT",
    "oldbalanceDest": 100000,
    "newbalanceDest": 150000
}


tests = [
    (0.99, transaction_1),
    (0.20, transaction_2),
    (0.05, transaction_3)
]

for index, (probability, transaction) in enumerate(
    tests, start=1
):

    result = calculate_hybrid_score(
        probability,
        transaction
    )

    print(f"\nTest {index}")
    print("Model probability:", result["model_probability"])
    print("Rule score:", result["rule_score"])
    print("Hybrid score:", result["hybrid_score"])
    print("Risk level:", result["risk_level"])
    print("Triggered rules:", result["triggered_rules"])
