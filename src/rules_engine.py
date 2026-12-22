
HIGH_AMOUNT_THRESHOLD = 1319706.66
BALANCE_TOLERANCE = 0.01


def evaluate_rules(transaction):
    """
    Evaluate deterministic transaction risk rules.

    Returns:
        rule_score: Total deterministic risk points.
        triggered_rules: Explanations for triggered rules.
    """

    rule_score = 0
    triggered_rules = []

    amount = float(transaction["amount"])
    transaction_type = transaction["transaction_type"]

    # Rule 1: High transaction amount
    if amount > HIGH_AMOUNT_THRESHOLD:
        rule_score += 20
        triggered_rules.append(
            "High transaction amount"
        )

    # Rule 2: Destination balance mismatch
    if transaction_type in ["CASH_IN", "TRANSFER"]:

        expected_balance = (
            float(transaction["oldbalanceDest"]) + amount
        )

        actual_balance = float(transaction["newbalanceDest"])

        balance_error = abs(
            expected_balance - actual_balance
        )

        if balance_error > BALANCE_TOLERANCE:
            rule_score += 30
            triggered_rules.append(
                "Destination balance mismatch"
            )

    return {
        "rule_score": rule_score,
        "triggered_rules": triggered_rules
    }
