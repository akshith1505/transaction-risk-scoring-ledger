
import pandas as pd
import numpy as np
import os

print("Loading cleaned dataset...")

df = pd.read_csv("processed/clean_transactions.csv")

print("Preparing sender-time groups...")

# PaySim step represents simulated hours.
# Aggregate transactions from the same sender at the same step.
step_stats = (
    df.groupby(["nameOrig", "step"], sort=False)
    .agg(
        step_count=("amount", "size"),
        step_amount_sum=("amount", "sum")
    )
    .reset_index()
)

step_stats = step_stats.sort_values(
    ["nameOrig", "step"]
).reset_index(drop=True)

# Convert PaySim steps into a time index.
step_stats["step_time"] = pd.to_timedelta(
    step_stats["step"], unit="h"
)

print("Calculating historical amount deviation...")

# Calculate cumulative totals, excluding the current step.
grouped = step_stats.groupby("nameOrig", sort=False)

step_stats["previous_count"] = (
    grouped["step_count"].cumsum()
    - step_stats["step_count"]
)

step_stats["previous_amount_sum"] = (
    grouped["step_amount_sum"].cumsum()
    - step_stats["step_amount_sum"]
)

step_stats["historical_mean"] = (
    step_stats["previous_amount_sum"]
    / step_stats["previous_count"].replace(0, np.nan)
)

current_average = (
    step_stats["step_amount_sum"] / step_stats["step_count"]
)

step_stats["amount_deviation"] = (
    np.log1p(current_average)
    - np.log1p(step_stats["historical_mean"].clip(lower=0))
).fillna(0)

print("Calculating 24-step transaction frequency...")

# Previous 24 hours, excluding the current step.
frequency = (
    step_stats.groupby("nameOrig", sort=False)
    .rolling("24h", on="step_time", closed="left")["step_count"]
    .sum()
    .reset_index(level=0, drop=True)
)
step_stats["transaction_frequency"] = frequency.fillna(0).to_numpy()

print("Calculating 5-step transaction velocity...")

# Previous 5 hours, excluding the current step.
velocity = (
    step_stats.groupby("nameOrig", sort=False)
    .rolling("5h", on="step_time", closed="left")["step_count"]
    .sum()
    .reset_index(level=0, drop=True)
)

step_stats["transaction_velocity"] = velocity.fillna(0).to_numpy()

print("Preparing final dataset...")

features = step_stats[
    [
        "nameOrig",
        "step",
        "transaction_frequency",
        "transaction_velocity",
        "historical_mean"
    ]
]

df = df.merge(
    features,
    on=["nameOrig", "step"],
    how="left",
    sort=False
)
df["amount_deviation"] = (
    np.log1p(df["amount"])
    - np.log1p(df["historical_mean"].clip(lower=0))
).fillna(0)

df.drop(columns=["historical_mean"], inplace=True)

os.makedirs("processed", exist_ok=True)

df.to_csv(
    "processed/transactions_with_features.csv",
    index=False
)

print("FEATURE ENGINEERING COMPLETED!")
print("Final dataset shape:", df.shape)
print("Saved: processed/transactions_with_features.csv")
