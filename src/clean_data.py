import pandas as pd
import os

# Load original dataset
df = pd.read_csv("dataset/paysim.csv")

# Create output directories
os.makedirs("processed", exist_ok=True)
os.makedirs("quarantine", exist_ok=True)

# Identify invalid records
invalid_mask = (
    (df["amount"] < 0) |
    (df["step"] <= 0) |
    (~df["isFraud"].isin([0, 1])) |
    (~df["isFlaggedFraud"].isin([0, 1])) |
    (~df["type"].isin([
        "PAYMENT", "TRANSFER", "CASH_OUT",
        "DEBIT", "CASH_IN"
    ])) |
    (df["nameOrig"].str.strip() == "") |
    (df["nameDest"].str.strip() == "")
)

# Separate valid and invalid records
clean_df = df[~invalid_mask].copy()
quarantine_df = df[invalid_mask].copy()
import pandas as pd
import numpy as np
import os

print("Loading original dataset...")

df = pd.read_csv("dataset/paysim.csv")

# Define valid transaction types
valid_types = [
    "PAYMENT",
    "TRANSFER",
    "CASH_OUT",
    "CASH_IN",
    "DEBIT"
]

# Identify invalid records
invalid_mask = (
    df.isnull().any(axis=1)
    | (df["amount"] < 0)
    | (df["step"] <= 0)
    | (~df["type"].isin(valid_types))
    | (~df["isFraud"].isin([0, 1]))
    | (~df["isFlaggedFraud"].isin([0, 1]))
    | (df["nameOrig"].str.strip() == "")
    | (df["nameDest"].str.strip() == "")
)

# Check numeric values are finite
numeric_columns = [
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest"
]

for col in numeric_columns:
    invalid_mask |= ~np.isfinite(df[col])

# Check negative balances
balance_columns = [
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest"
]

for col in balance_columns:
    invalid_mask |= df[col] < 0

# Separate records
clean_df = df.loc[~invalid_mask].copy()
quarantine_df = df.loc[invalid_mask].copy()

# Add quarantine reasons
quarantine_df["quarantine_reason"] = "Invalid data"

# Create folders
os.makedirs("processed", exist_ok=True)
os.makedirs("quarantine", exist_ok=True)

# Save datasets
clean_df.to_csv(
    "processed/clean_transactions.csv",
    index=False
)

quarantine_df.to_csv(
    "quarantine/invalid_transactions.csv",
    index=False
)

# Display results
print("\nCLEANING COMPLETED")

print("Original records:", len(df))
print("Clean records:", len(clean_df))
print("Quarantined records:", len(quarantine_df))

print("\nZero-amount transactions retained:",
      (clean_df["amount"] == 0).sum())

print("\nFraud records retained:",
      clean_df["isFraud"].sum())

print("\nFiles saved successfully!")