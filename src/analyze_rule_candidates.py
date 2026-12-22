import pandas as pd

df = pd.read_csv("processed/model_data/train.csv")

amount_threshold = df["amount"].quantile(0.99)

rules = {
    "High amount": df["amount"] > amount_threshold,
    "Frequency indicator": df["transaction_frequency"] == 1,
    "Velocity indicator": df["transaction_velocity"] == 1,
    "Nonzero amount deviation": df["amount_deviation"] != 0,
}

print("Candidate amount threshold:", round(amount_threshold, 2))

print("\nNonzero amount deviation count:")
print((df["amount_deviation"] != 0).sum())

print("\nRule performance on training data:")

for name, matched in rules.items():
    total = int(matched.sum())
    fraud = int(df.loc[matched, "isFraud"].sum())

    fraud_rate = fraud / total if total else 0

    print(f"\n{name}")
    print("Matched transactions:", total)
    print("Fraud transactions matched:", fraud)
    print("Fraud rate among matches:", round(fraud_rate * 100, 4), "%")

print("\nRule candidate analysis completed.")