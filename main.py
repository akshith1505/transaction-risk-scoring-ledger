import pandas as pd

# Load the dataset
df = pd.read_csv("dataset/paysim.csv")

print("Dataset loaded successfully!")

# Display first 5 records
print("\nFirst 5 records:")
print(df.head())

# Display dataset dimensions
print("\nDataset shape:")
print(df.shape)

# Display column names
print("\nColumn names:")
print(df.columns.tolist())
# Dataset structure
print("\nDATASET INFORMATION")
df.info()

# Column names and data types
print("\nCOLUMN DATA TYPES:")
print(df.dtypes)

# Missing values
print("\nMISSING VALUES:")
print(df.isnull().sum())

# Duplicate records
print("\nDUPLICATE RECORDS:")
print(df.duplicated().sum())
# Fraud distribution
print("\nFRAUD DISTRIBUTION:")
print(df["isFraud"].value_counts())

print("\nFRAUD PERCENTAGE:")
print(df["isFraud"].value_counts(normalize=True) * 100)
print("\n========== DATA QUALITY CHECKS ==========")

# 1. Transaction types
print("\nTransaction types:")
print(df["type"].value_counts())

# 2. Transaction amount analysis
print("\nAmount statistics:")
print(df["amount"].describe())

print("\nZero amount transactions:", (df["amount"] == 0).sum())
print("Negative amount transactions:", (df["amount"] < 0).sum())

# 3. Negative balance checks
balance_columns = [
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest"
]

for col in balance_columns:
    print(f"Negative values in {col}:",
          (df[col] < 0).sum())

# 4. Invalid fraud labels
print("\nInvalid fraud labels:",
      (~df["isFraud"].isin([0, 1])).sum())

print("Invalid flagged fraud labels:",
      (~df["isFlaggedFraud"].isin([0, 1])).sum())

# 5. Empty account IDs
print("\nEmpty sender IDs:",
      (df["nameOrig"].str.strip() == "").sum())

print("Empty receiver IDs:",
      (df["nameDest"].str.strip() == "").sum())

# 6. Invalid transaction types
valid_types = [
    "PAYMENT",
    "TRANSFER",
    "CASH_OUT",
    "DEBIT",
    "CASH_IN"
]

print("\nInvalid transaction types:",
      (~df["type"].isin(valid_types)).sum())

# 7. Invalid time steps
print("\nInvalid time steps:",
      (df["step"] <= 0).sum())
# Inspect zero-amount transactions

zero_transactions = df[df["amount"] == 0]

print("\nZERO AMOUNT TRANSACTIONS:")
print("Total:", len(zero_transactions))

print("\nZero amount transaction details:")
print(zero_transactions.to_string(index=False))

print("\nFraud distribution among zero amount transactions:")
print(zero_transactions["isFraud"].value_counts())

print("\nTransaction types among zero amount transactions:")
print(zero_transactions["type"].value_counts())