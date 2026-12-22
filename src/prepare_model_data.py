
import pandas as pd
import os

print("Loading feature-engineered dataset...")

df = pd.read_csv("processed/transactions_with_features.csv")

# Define chronological periods
train_df = df[df["step"] <= 300].copy()
validation_df = df[
    (df["step"] > 300) & (df["step"] <= 500)
].copy()
test_df = df[df["step"] > 500].copy()

# Model input columns
feature_columns = [
    "type",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
    "transaction_frequency",
    "transaction_velocity",
    "amount_deviation"
]

target_column = "isFraud"

# Keep only required columns
train_df = train_df[feature_columns + [target_column]]
validation_df = validation_df[feature_columns + [target_column]]
test_df = test_df[feature_columns + [target_column]]

# One-hot encode transaction type consistently
train_df = pd.get_dummies(
    train_df,
    columns=["type"],
    dtype="int8"
)

validation_df = pd.get_dummies(
    validation_df,
    columns=["type"],
    dtype="int8"
)

test_df = pd.get_dummies(
    test_df,
    columns=["type"],
    dtype="int8"
)

# Align columns across all datasets
validation_df = validation_df.reindex(
    columns=train_df.columns,
    fill_value=0
)

test_df = test_df.reindex(
    columns=train_df.columns,
    fill_value=0
)

# Save datasets
os.makedirs("processed/model_data", exist_ok=True)

train_df.to_csv(
    "processed/model_data/train.csv", index=False
)

validation_df.to_csv(
    "processed/model_data/validation.csv", index=False
)

test_df.to_csv(
    "processed/model_data/test.csv", index=False
)

print("\nMODEL DATA PREPARATION COMPLETED!")

print("Training rows:", len(train_df))
print("Validation rows:", len(validation_df))
print("Testing rows:", len(test_df))

print("\nTraining fraud distribution:")
print(train_df[target_column].value_counts())

print("\nValidation fraud distribution:")
print(validation_df[target_column].value_counts())

print("\nTesting fraud distribution:")
print(test_df[target_column].value_counts())

print("\nModel features:")
print(train_df.drop(columns=[target_column]).columns.tolist())
