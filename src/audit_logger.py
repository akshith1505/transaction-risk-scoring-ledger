
import csv
import os
from datetime import datetime

AUDIT_FILE = "reports/audit_ledger.csv"

AUDIT_FIELDS = [
    "timestamp",
    "amount",
    "transaction_type",
    "model_probability",
    "rule_score",
    "hybrid_score",
    "risk_level",
    "decision",
    "triggered_rules"
]


def save_audit_record(transaction, result):

    # Create reports folder if it does not exist
    os.makedirs("reports", exist_ok=True)

    # Check whether the CSV file already exists
    file_exists = os.path.isfile(AUDIT_FILE)

    record = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "amount": transaction["amount"],
        "transaction_type": transaction["transaction_type"],
        "model_probability": result["model_probability"],
        "rule_score": result["rule_score"],
        "hybrid_score": result["hybrid_score"],
        "risk_level": result["risk_level"],
        "decision": result["decision"],
        "triggered_rules": "; ".join(result["triggered_rules"])
    }

    # Append the new record to the CSV file
    with open(AUDIT_FILE, "a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=AUDIT_FIELDS)

        if not file_exists:
            writer.writeheader()

        writer.writerow(record)
