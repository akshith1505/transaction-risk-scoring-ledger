
import pandas as pd

print("Loading feature-engineered dataset...")

df = pd.read_csv("processed/transactions_with_features.csv")

features = [
    "transaction_frequency",
    "transaction_velocity",
    "amount_deviation"
]

print("\nDataset shape:")
print(df.shape)

print("\nFirst 10 feature records:")
print(df[features].head(10))

print("\nMissing values:")
print(df[features].isnull().sum())

print("\nFeature statistics:")
print(df[features].describe())

print("\nChecking negative frequency or velocity:")
print(
    (df["transaction_frequency"] < 0).sum(),
    (df["transaction_velocity"] < 0).sum()
)

print("\nChecking feature variation:")
for feature in features:
    print(feature, "Unique values:", df[feature].nunique())

print("\nVerification completed!")
