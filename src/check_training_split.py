
import pandas as pd

print("Loading dataset...")

df = pd.read_csv("processed/transactions_with_features.csv")

# Use the 80th percentile of the PaySim step as the cutoff
cutoff = df["step"].quantile(0.80)

train = df[df["step"] <= cutoff]
test = df[df["step"] > cutoff]

print("\nTime-based split cutoff:", cutoff)

print("\nTraining dataset:")
print("Rows:", len(train))
print("Step range:", train["step"].min(), "-", train["step"].max())

print("\nTesting dataset:")
print("Rows:", len(test))
print("Step range:", test["step"].min(), "-", test["step"].max())

print("\nTraining fraud distribution:")
print(train["isFraud"].value_counts())
print(train["isFraud"].value_counts(normalize=True) * 100)

print("\nTesting fraud distribution:")
print(test["isFraud"].value_counts())
print(test["isFraud"].value_counts(normalize=True) * 100)

print("\nTraining split check completed!")
