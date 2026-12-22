import pandas as pd

print("Loading training data...")
df = pd.read_csv("processed/model_data/train.csv")

print("\nTransaction amount percentiles:")
print(df["amount"].quantile([
    0.50, 0.75, 0.90, 0.95, 0.99, 0.999
]))

print("\nAmount deviation percentiles:")
print(df["amount_deviation"].quantile([
    0.50, 0.75, 0.90, 0.95, 0.99, 0.999
]))

print("\nTransaction frequency distribution:")
print(df["transaction_frequency"].value_counts())

print("\nTransaction velocity distribution:")
print(df["transaction_velocity"].value_counts())

print("\nAverage amount by transaction type:")

type_columns = [
    "type_CASH_IN",
    "type_CASH_OUT",
    "type_DEBIT",
    "type_PAYMENT",
    "type_TRANSFER"
]

for column in type_columns:
    subset = df[df[column] == 1]

    if not subset.empty:
        print(
            column,
            "Count:", len(subset),
            "Average amount:", round(subset["amount"].mean(), 2)
        )

print("\nRule threshold analysis completed.")