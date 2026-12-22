from flask import Flask, render_template, request, redirect, url_for, session
from src.risk_engine import TransactionRiskEngine
from src.audit_logger import save_audit_record

import csv
import os
import numpy as np
import pandas as pd

from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score
)

from src.rules_engine import HIGH_AMOUNT_THRESHOLD, BALANCE_TOLERANCE


app = Flask(__name__)
app.secret_key = "transaction-risk-ledger-local-secret"

risk_engine = TransactionRiskEngine()

transaction_history = []
latest_result = None
latest_transaction = None


# PAGE 1: HOME PAGE - TRANSACTION INPUT ONLY


@app.route("/", methods=["GET", "POST"])
def dashboard():

    global latest_result, latest_transaction

    error = None

    if request.method == "POST":

        action = request.form.get("action", "score")

        # RESET BUTTON
        if action == "reset":
            session.pop("form_values", None)
            latest_result = None
            latest_transaction = None
            return redirect(url_for("dashboard"))

        # Save entered values immediately, even if scoring fails
        session["form_values"] = {
            "amount": request.form.get("amount", ""),
            "transaction_type": request.form.get("transaction_type", "CASH_IN"),
            "oldbalanceOrg": request.form.get("oldbalanceOrg", ""),
            "newbalanceOrig": request.form.get("newbalanceOrig", ""),
            "oldbalanceDest": request.form.get("oldbalanceDest", ""),
            "newbalanceDest": request.form.get("newbalanceDest", ""),
            "transaction_frequency": request.form.get("transaction_frequency", ""),
            "transaction_velocity": request.form.get("transaction_velocity", ""),
            "amount_deviation": request.form.get("amount_deviation", "")
        }

        try:
            transaction = {
                "amount": float(request.form["amount"]),
                "oldbalanceOrg": float(request.form["oldbalanceOrg"]),
                "newbalanceOrig": float(request.form["newbalanceOrig"]),
                "oldbalanceDest": float(request.form["oldbalanceDest"]),
                "newbalanceDest": float(request.form["newbalanceDest"]),
                "transaction_frequency": int(request.form["transaction_frequency"]),
                "transaction_velocity": int(request.form["transaction_velocity"]),
                "amount_deviation": float(request.form["amount_deviation"]),
                "type_CASH_IN": 0,
                "type_CASH_OUT": 0,
                "type_DEBIT": 0,
                "type_PAYMENT": 0,
                "type_TRANSFER": 0,
                "transaction_type": request.form["transaction_type"]
            }

            transaction_type = transaction["transaction_type"]
            transaction["type_" + transaction_type] = 1

            result = risk_engine.score_transaction(transaction)

            # Save audit record
            save_audit_record(transaction, result)

            # Add transaction to history
            transaction_history.insert(0, {
                "time": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
                "amount": transaction["amount"],
                "transaction_type": transaction_type,
                "model_probability": result["model_probability"],
                "hybrid_score": result["hybrid_score"],
                "risk_level": result["risk_level"],
                "decision": result["decision"]
            })

            del transaction_history[50:]

            # Store latest result and transaction
            latest_result = result
            latest_transaction = transaction.copy()

            return redirect(url_for("results"))

        except (ValueError, KeyError) as e:
            error = f"Invalid transaction input: {e}"

    return render_template(
        "dashboard.html",
        error=error,
        form_values=session.get("form_values", {})
    )


# PAGE 2: RESULTS AND TRANSACTION HISTORY

@app.route("/results")
def results():

    if latest_result is None:
        return redirect(url_for("dashboard"))

    return render_template(
        "results.html",
        result=latest_result,
        history=transaction_history,
        transaction=latest_transaction
    )

@app.route("/reset")
def reset():

    global latest_result, latest_transaction

    latest_result = None
    latest_transaction = None

    return redirect(url_for("dashboard"))


# AUDIT LEDGER PAGE
@app.route("/audit")
def audit():

    audit_file = "reports/audit_ledger.csv"
    records = []

    if os.path.exists(audit_file):
        with open(audit_file, "r", newline="", encoding="utf-8") as file:
            reader = csv.DictReader(file)
            records = list(reader)

    records.reverse()

    return render_template("audit.html", records=records)


# MODEL EVALUATION PAGE
@app.route("/evaluate")
def evaluate_model():

    test_data = pd.read_csv("processed/model_data/test.csv")

    X_test = test_data[risk_engine.model.get_booster().feature_names].astype(np.float32)
    y_test = test_data["isFraud"].astype(int)

    probabilities = risk_engine.model.predict_proba(X_test)[:, 1]

    high_amount_rule = (
        test_data["amount"].to_numpy() > HIGH_AMOUNT_THRESHOLD
    )

    destination_mismatch = (
        np.abs(
            test_data["oldbalanceDest"].to_numpy()
            + test_data["amount"].to_numpy()
            - test_data["newbalanceDest"].to_numpy()
        ) > BALANCE_TOLERANCE
    )

    applicable_type = (
        (test_data["type_CASH_IN"].to_numpy() == 1)
        | (test_data["type_TRANSFER"].to_numpy() == 1)
    )

    balance_rule = destination_mismatch & applicable_type

    rule_scores = (
        high_amount_rule.astype(int) * 20
        + balance_rule.astype(int) * 30
    )

    hybrid_scores = (
        0.99 * probabilities * 100
        + 0.01 * rule_scores
    )

    predictions = (
        hybrid_scores >= risk_engine.threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_test, predictions, labels=[0, 1]
    ).ravel()

    metrics = {
        "total": len(y_test),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "precision": precision_score(y_test, predictions, zero_division=0) * 100,
        "recall": recall_score(y_test, predictions, zero_division=0) * 100,
        "f1": f1_score(y_test, predictions, zero_division=0) * 100,
        "fpr": (fp / (fp + tn) * 100) if (fp + tn) else 0,
        "pr_auc": average_precision_score(y_test, probabilities)
    }

    return render_template("evaluation.html", metrics=metrics)


if __name__ == "__main__":
    app.run(debug=True)
