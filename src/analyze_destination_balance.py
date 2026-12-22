import pandas as pd

df = pd.read_csv("processed/model_data/train.csv")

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

# Expected destination balance after CASH_IN and TRANSFER
mask = df["transaction_type"].isin(["CASH_IN", "TRANSFER"])

df["destination_balance_error"] = (
    df["oldbalanceDest"]
    + df["amount"]
    - df["newbalanceDest"]
).abs()

df["destination_balance_mismatch"] = (
    mask & (df["destination_balance_error"] > 0.01)
)

print("\nDestination balance mismatch by fraud label:")

print(
    df.groupby("isFraud")["destination_balance_mismatch"]
    .agg(["count", "sum", "mean"])
)

print("\nFraud transactions with destination mismatch:")
print(
    df.loc[
        df["isFraud"] == 1,
        "destination_balance_mismatch"
    ].value_counts()
)

print("\nDestination balance analysis completed.")