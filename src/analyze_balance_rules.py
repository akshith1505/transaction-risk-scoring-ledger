import pandas as pd
import numpy as np

df = pd.read_csv("processed/model_data/train.csv")

# Recover transaction type from one-hot columns
type_columns = [
    "type_CASH_IN",
    "type_CASH_OUT",
    "type_DEBIT",
    "type_PAYMENT",
    "type_TRANSFER"
]

df["transaction_type"] = (
    df[type_columns].idxmax(axis=1).str.replace("type_", "", regex=False)
)

# Expected sender balance after CASH_OUT and TRANSFER
mask = df["transaction_type"].isin(["CASH_OUT", "TRANSFER"])

df["origin_balance_error"] = (
    df["oldbalanceOrg"]
    - df["amount"]
    - df["newbalanceOrig"]
).abs()

df["origin_balance_mismatch"] = (
    mask & (df["origin_balance_error"] > 0.01)
)

print("\nFraud distribution by transaction type:")
print(
    df.groupby("transaction_type")["isFraud"]
    .agg(["count", "sum", "mean"])
)

print("\nSender balance mismatch analysis:")

print(
    df.groupby("isFraud")["origin_balance_mismatch"]
    .agg(["count", "sum", "mean"])
)

print("\nFraud transactions with sender balance mismatch:")
print(
    df.loc[df["isFraud"] == 1, "origin_balance_mismatch"]
    .value_counts()
)

print("\nBalance rule analysis completed.")