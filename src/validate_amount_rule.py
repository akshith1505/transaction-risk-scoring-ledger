import pandas as pd

df = pd.read_csv("processed/model_data/validation.csv")

# Keep the threshold calculated from training data.
threshold = 1319706.66

df["high_amount"] = df["amount"] > threshold

print("High amount threshold:", threshold)

print("\nValidation high-amount rule results:")

print(
    df.groupby("isFraud")["high_amount"]
    .agg(["count", "sum", "mean"])
)

print("\nValidation high-amount analysis completed.")