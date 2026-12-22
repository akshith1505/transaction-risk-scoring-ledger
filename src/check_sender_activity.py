
import pandas as pd

print("Loading dataset...")

df = pd.read_csv("processed/transactions_with_features.csv")

print("\nTotal transactions:", len(df))
print("Unique sender accounts:", df["nameOrig"].nunique())

sender_counts = df.groupby("nameOrig").size()

print("\nSender activity statistics:")
print(sender_counts.describe())

print("\nSenders with multiple transactions:")
print((sender_counts > 1).sum())

print("\nTransactions with non-zero frequency:")
print((df["transaction_frequency"] > 0).sum())

print("\nTransactions with non-zero velocity:")
print((df["transaction_velocity"] > 0).sum())

print("\nLargest amount deviations:")
print(
    df.nlargest(10, "amount_deviation")[
        ["step", "amount", "transaction_frequency",
         "transaction_velocity", "amount_deviation"]
    ]
)

print("\nSender activity check completed!")
