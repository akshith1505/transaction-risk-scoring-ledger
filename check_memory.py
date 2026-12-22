import pandas as pd
import os

file_path = "processed/clean_transactions.csv"

print("Checking dataset memory usage...")

# Read only 100,000 rows
df = pd.read_csv(file_path, nrows=100000)

print("\nDataset information:")
print("Rows:", len(df))
print("Columns:", len(df.columns))

print("\nColumn data types:")
print(df.dtypes)

# Calculate memory usage
memory = df.memory_usage(deep=True).sum() / (1024 ** 2)

print("\nMemory used by 100,000 rows:", round(memory, 2), "MB")
print("CSV file size:", round(os.path.getsize(file_path) / (1024 ** 2), 2), "MB")

print("\nMemory check completed!")