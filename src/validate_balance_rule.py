import pandas as pd

df = pd.read_csv("processed/model_data/validation.csv")

type_columns = [
    "type_CASH_IN",
    "type_CASH_OUT",
    "type_DEBIT",
    "type_PAYMENT",
    "type_TRANSFER"
]

df["transaction_type"] = (
    df[type_columns]
    .idxmax(axis=1)
    .str.replace("type_", "", regex=False)
)

mask = df["transaction_type"].isin(["CASH_IN", "TRANSFER"])

df["destination_balance_error"] = (
    df["oldbalanceDest"]
    + df["amount"]
    - df["newbalanceDest"]
).abs()

df["destination_balance_mismatch"] = (
    mask & (df["destination_balance_error"] > 0.01)
)

print("\nValidation destination mismatch by fraud label:")

print(
    df.groupby("isFraud")["destination_balance_mismatch"]
    .agg(["count", "sum", "mean"])
)

print("\nValidation rule analysis completed.")