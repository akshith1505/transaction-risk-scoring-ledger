
from src.rules_engine import evaluate_rules

def calculate_hybrid_score(model_probability, transaction):

    rule_result = evaluate_rules(transaction)

    rule_score = rule_result["rule_score"]

    hybrid_score = (
        0.99 * model_probability * 100
        + 0.01 * rule_score
    )

    if hybrid_score >= 70:
        risk_level = "HIGH"
    elif hybrid_score >= 40:
        risk_level = "MEDIUM"
    else:
        risk_level = "LOW"

    return {
        "model_probability": round(
            model_probability, 6
        ),
        "rule_score": rule_score,
        "hybrid_score": round(
            hybrid_score, 2
        ),
        "risk_level": risk_level,
        "triggered_rules": rule_result[
            "triggered_rules"
        ]
    }
